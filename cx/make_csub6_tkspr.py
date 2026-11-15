"""REGIME-ROUTED + SPREAD-CONDITIONED package with the mgu16x kernel:
- set A (small-tick regimes 0, 1, 2) and set B (large tick regime 3) of streaming minGRU nets.
- For 15-bin price-space tick models (--tick 3), (m1, m0) is indexed by (regime r, instantaneous spread s_t in {0,1,2,3})
  decoded from the 22 price columns via spread_w.npy (+0.0015..+0.0022 on r2 at zero retraining cost).
- Also supports Dual-Grid 40-bin models (--tick 5 / --tick 6, nb=40: 15 price bins + 25 tick bins).
usage: python make_csub6_tkspr.py <out_dir> [--aw w0,w1,w2] --a ck1 ck2 ... --b ck3 ck4 ..."""
import sys, os, shutil, zipfile, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/cx/cmg')
from pack import pack16x, CMinGRU16X
from common import EDGES, CLIP, WARM, D

SOL = r'''"""Alfa Connectome submission: regime-routed + spread-conditioned averages of streaming minGRU networks, evaluated row by row by a C kernel
(AVX2/F16C, half-precision weights) through ctypes."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import ctypes as C, subprocess, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
NF = 112
WARM = 99


def _sbuf(h):
    d, H, L, nb, U, E, S, SS, HI, SX = [int(v) for v in h]
    return NF + 1 + 44 + L * H + 2 * SX * NF + 7 * d + 2 * NF + 176 + 6 * max(d, H) + 2 * nb + max(2 * E + 16, 4 * SS + 48, 6 * SS + 16 + 2 * HI + 32) + (8 * d + 400) + 2 * SX * NF + 64


class _Eng:
    def __init__(self, lib, z, tag):
        dims = z[tag + "_dims"].astype(np.int32); self.nm = len(dims)
        self.hdr = np.ascontiguousarray(dims.ravel()); P = C.POINTER(C.c_float); PH = C.POINTER(C.c_uint16)
        self.S = [np.zeros(_sbuf(h), np.float32) for h in dims]
        self.Sp = (P * self.nm)(*[s.ctypes.data_as(P) for s in self.S]); self.hp = self.hdr.ctypes.data_as(C.POINTER(C.c_int))
        self.Wf = [np.ascontiguousarray(z["%s_f%d" % (tag, i)]).copy() for i in range(self.nm)]; self.Wh = [np.ascontiguousarray(z["%s_h%d" % (tag, i)]).copy() for i in range(self.nm)]
        self.Wfp = (P * self.nm)(*[w.ctypes.data_as(P) for w in self.Wf]); self.Whp = (PH * self.nm)(*[w.ctypes.data_as(PH) for w in self.Wh])
        self.m10 = [(i, np.ascontiguousarray(z["%s_m10_%d" % (tag, i)], np.float32)) for i in range(self.nm) if ("%s_m10_%d" % (tag, i)) in z]
        self.m10s = [(i, np.ascontiguousarray(z["%s_m10s_%d" % (tag, i)], np.float32)) for i in range(self.nm) if ("%s_m10s_%d" % (tag, i)) in z]
        self.hwr = [(i, np.ascontiguousarray(z["%s_hwr_%d" % (tag, i)], np.float16)) for i in range(self.nm) if ("%s_hwr_%d" % (tag, i)) in z]
        self.hbr = [(i, np.ascontiguousarray(z["%s_hbr_%d" % (tag, i)], np.float32)) for i in range(self.nm) if ("%s_hbr_%d" % (tag, i)) in z]
        self.sw = np.ascontiguousarray(z["sw"], np.float32) if "sw" in z else None
        self.reg = 3 if tag == "b" else 0
        self.last_st = -1
        self.out = np.zeros(2, np.float32); self.op = self.out.ctypes.data_as(P); self.xb = np.zeros(NF, np.float32); self.xp = self.xb.ctypes.data_as(P)
        self.f = lib.mg_step; self.args = (self.nm, self.hp, self.Wfp, self.Whp, self.Sp, self.xp, self.op); self.reset()

    def set_reg(self, r):
        self.reg = r; self.last_st = -1
        for i, hw in self.hwr:
            self.Wh[i][-hw.shape[1]:] = hw[r]
        for i, hb in self.hbr:
            n2 = hb.shape[1]
            self.Wf[i][-3 * n2 : -2 * n2] = hb[r]
        for i, m in self.m10:
            self.Wf[i][-m.shape[1]:] = m[r]
        for i, ms in self.m10s:
            self.Wf[i][-ms.shape[2]:] = ms[r, 0]

    def reset(self):
        self.last_st = -1
        for s in self.S:
            s[:] = 0.0; s[NF] = 1.0

    def step(self, x):
        self.xb[:] = x
        if self.m10s and self.sw is not None and (self.reg == 0 or self.reg == 2):
            w = self.sw[self.reg]
            st = int(np.rint(np.dot(self.xb[:22], w[:22]) + w[22])) - 1
            if st < 0: st = 0
            elif st > 3: st = 3
            if st != self.last_st:
                self.last_st = st
                r = self.reg
                for i, ms in self.m10s:
                    self.Wf[i][-ms.shape[2]:] = ms[r, st]
        self.f(*self.args); return self.out


def _selftest(lib, z):
    try:
        for tag in ("a", "b"):
            e = _Eng(lib, z, tag); out = np.stack([e.step(x).copy() for x in z["ref_x"]])
            if not (np.isfinite(out).all() and np.abs(out - z["ref_" + tag]).max() < 5e-3):
                return False
        return True
    except Exception:
        return False


class PredictionModel:
    def __init__(self):
        z = np.load(HERE / "weights.npz"); self._tmp = tempfile.mkdtemp(prefix="mgx_"); lib = None
        cands = [HERE / "mgu16x_avx2.so"]
        for so in cands:
            try:
                l = C.CDLL(str(so)); l.mg_step.restype = None
                if _selftest(l, z):
                    lib = l; break
            except Exception:
                pass
        if lib is None:
            so = Path(self._tmp) / "mgu16x.so"
            subprocess.run(["gcc", "-O3", "-mavx2", "-mfma", "-mf16c", "-ffast-math", "-shared", "-fPIC", "-o", str(so), str(HERE / "mgu16x.c"), "-lm"], capture_output=True, timeout=180)
            l = C.CDLL(str(so)); l.mg_step.restype = None
            if not _selftest(l, z):
                raise RuntimeError("C kernel self-test failed")
            lib = l
        self.A = _Eng(lib, z, "a"); self.B = _Eng(lib, z, "b")
        self.mu = z["clf_mu"].astype(np.float64); self.sd = z["clf_sd"].astype(np.float64); self.cw = z["clf_coef"].astype(np.float64); self.cb = z["clf_b"].astype(np.float64)
        self.seq = None

    def _start(self):
        self.A.reset(); self.B.reset(); self.route = None; self.n = 0; self.prev = None
        self.s1 = np.zeros(NF); self.s2 = np.zeros(NF); self.sad = np.zeros(NF); self.sch = np.zeros(NF)

    def _decide(self):
        n = max(self.n, 1); nd = max(self.n - 1, 1); m = self.s1 / n; v = np.maximum(self.s2 / n - m * m, 0.0)
        f = np.concatenate([m, np.sqrt(v), self.sad / nd, self.sch / nd]); lg = ((f - self.mu) / self.sd) @ self.cw.T + self.cb
        reg = int(np.argmax(lg)) if np.isfinite(lg).all() else 0
        if reg != 3:
            self.A.set_reg(reg)
        return reg == 3

    def predict(self, data_point):
        if data_point.seq_ix != self.seq:
            self.seq = data_point.seq_ix; self._start()
        x = data_point.state
        if self.route is None:
            xs = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            self.s1 += xs; self.s2 += xs * xs
            if self.prev is not None:
                dd = np.abs(xs - self.prev); self.sad += dd; self.sch += (dd > 1e-6)
            self.prev = xs; self.n += 1
            if self.n >= WARM or data_point.need_prediction:
                self.route = self._decide()
            ya = self.A.step(x); yb = self.B.step(x)
            if not data_point.need_prediction:
                return None
            return (yb if self.route else ya).copy()
        y = (self.B if self.route else self.A).step(x)
        return y.copy() if data_point.need_prediction else None
'''

SW = np.load('/workspace/cx/eda2/f4_prevedibilita/spread_w.npy').astype(np.float32)
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
_M1RS_15 = None
_M1RS_25_T5 = None


def get_m1rs_15():
    global _M1RS_15
    if _M1RS_15 is not None:
        return _M1RS_15
    TX = np.load(D + 'train_x.npy', mmap_mode='r')
    TY = np.load(D + 'train_y.npy', mmap_mode='r')
    TU = np.load(D + 'train_unit.npy')
    TR = np.argmin(np.abs(TU[:, None] - UNITS[None]), 1)
    edges = torch.tensor(EDGES, device='cuda', dtype=torch.float32)
    m1rs = np.zeros((4, 4, 2, 15), np.float32)
    m0rs = np.full((4, 4, 2, 15), 1e-3, np.float32)
    for r in range(4):
        sel = np.where(TR == r)[0][:800]
        x = np.asarray(TX[sel, WARM:, :22], dtype=np.float32)
        spr = np.clip(np.rint(x @ SW[r, :22] + SW[r, 22]).astype(np.int64) - 1, 0, 3).reshape(-1)
        st = torch.from_numpy(spr).cuda()
        yr = torch.from_numpy(np.asarray(TY[sel, WARM:])).cuda().float().reshape(-1, 2)
        ys = yr.clamp(-CLIP, CLIP)
        for s_ in range(4):
            ms = (st == s_)
            if ms.sum() < 100:
                continue
            for k in range(2):
                b = torch.bucketize(ys[ms, k].contiguous(), edges)
                cnt = torch.bincount(b, minlength=15).float().clamp_min(1)
                m1_ = (torch.bincount(b, weights=(ys[ms, k].abs() * ys[ms, k]).double(), minlength=15).float() / cnt).cpu().numpy()
                mz_ = (torch.bincount(b, weights=ys[ms, k].abs().double(), minlength=15).float() / cnt).cpu().numpy()
                m1rs[r, s_, k] = m1_
                m0rs[r, s_, k] = np.where(mz_ > 0, mz_, 1e-3)
    _M1RS_15 = (m1rs, m0rs)
    return _M1RS_15


def get_m1rs_25_t5():
    global _M1RS_25_T5
    if _M1RS_25_T5 is not None:
        return _M1RS_25_T5
    TX = np.load(D + 'train_x.npy', mmap_mode='r')
    TY = np.load(D + 'train_y.npy', mmap_mode='r')
    TU = np.load(D + 'train_unit.npy')
    TR = np.argmin(np.abs(TU[:, None] - UNITS[None]), 1)
    edges25 = torch.tensor([-14.5, -12.5, -10.5] + [k + 0.5 for k in range(-9, 9)] + [10.5, 12.5, 14.5], device='cuda', dtype=torch.float32)
    m1rs = np.zeros((4, 4, 2, 25), np.float32)
    m0rs = np.full((4, 4, 2, 25), 1e-3, np.float32)
    for r in range(4):
        sel = np.where(TR == r)[0][:800]
        x = np.asarray(TX[sel, WARM:, :22], dtype=np.float32)
        spr = np.clip(np.rint(x @ SW[r, :22] + SW[r, 22]).astype(np.int64) - 1, 0, 3).reshape(-1)
        st = torch.from_numpy(spr).cuda()
        yr = torch.from_numpy(np.asarray(TY[sel, WARM:])).cuda().float().reshape(-1, 2)
        ys = yr.clamp(-CLIP, CLIP)
        yt25 = ys / float(UNITS[r])
        for s_ in range(4):
            ms = (st == s_)
            if ms.sum() < 100:
                continue
            for k in range(2):
                b = torch.bucketize(yt25[ms, k].contiguous(), edges25)
                cnt = torch.bincount(b, minlength=25).float().clamp_min(1)
                m1_ = (torch.bincount(b, weights=(ys[ms, k].abs() * ys[ms, k]).double(), minlength=25).float() / cnt).cpu().numpy()
                mz_ = (torch.bincount(b, weights=ys[ms, k].abs().double(), minlength=25).float() / cnt).cpu().numpy()
                m1rs[r, s_, k] = m1_
                m0rs[r, s_, k] = np.where(mz_ > 0, mz_, 1e-3)
    _M1RS_25_T5 = (m1rs, m0rs)
    return _M1RS_25_T5


def pack16x_tk(path, is_b=False, scale_r=None):
    (Fp, Hp), dims = pack16x(path)
    ck = torch.load(path, weights_only=False, map_location='cpu')
    sd = {k: v.double().numpy() for k, v in ck['sd'].items()}
    nb = int(dims[3])
    tick = ck.get('cfg', {}).get('tick', 0)
    if scale_r is None:
        scale_r = [1.0, 1.0, 1.0, 1.0]
    hwr = None; hbr = None
    if not is_b and 'head_w_r' in ck and 'head_b_r' in ck:
        hwr = np.ascontiguousarray(ck['head_w_r'].float().numpy()[:, :2 * nb].reshape(4, -1), dtype=np.float16)
        hbr = np.ascontiguousarray(ck['head_b_r'].float().numpy()[:, :2 * nb].reshape(4, -1), dtype=np.float32)
        Hp = Hp.copy(); Fp = Fp.copy()
        Hp[-hwr.shape[1]:] = hwr[0]
        n2 = hbr.shape[1]
        Fp[-3 * n2 : -2 * n2] = hbr[0]
    if not is_b and tick in (3, 7) and nb == 15:
        m1rs, m0rs = get_m1rs_15()
        m10s = np.zeros((4, 4, 4 * nb), np.float32)
        for r in range(4):
            for s_ in range(4):
                if r in (0, 2):
                    m10s[r, s_] = np.concatenate([(m1rs[r, s_] * scale_r[r]).ravel(), m0rs[r, s_].ravel()]).astype(np.float32)
                else:
                    m10s[r, s_] = np.concatenate([(sd['m1r'][r] * scale_r[r]).ravel(), sd['m0r'][r].ravel()]).astype(np.float32)
        Fp = Fp.copy()
        Fp[-4 * nb:] = m10s[0, 0]
        return (Fp, Hp), dims, None, m10s, hwr, hbr
    if not is_b and tick in (5, 6) and nb == 40:
        m1rs, m0rs = get_m1rs_15()
        m1rs25, m0rs25 = get_m1rs_25_t5()
        w15 = ck.get('w15', [0.65, 0.50, 0.40, 0.45])
        m10s = np.zeros((4, 4, 4 * nb), np.float32)
        for r in range(4):
            for s_ in range(4):
                m1_40 = sd['m1r'][r].copy(); m0_40 = sd['m0r'][r].copy()
                if r in (0, 2):
                    m1_40[:, :15] = m1rs[r, s_] * w15[r]
                    m0_40[:, :15] = m0rs[r, s_]
                    m1_40[:, 15:] = m1rs25[r, s_] * (1.0 - w15[r])
                    m0_40[:, 15:] = m0rs25[r, s_]
                m10s[r, s_] = np.concatenate([(m1_40 * scale_r[r]).ravel(), m0_40.ravel()]).astype(np.float32)
        Fp = Fp.copy()
        Fp[-4 * nb:] = m10s[0, 0]
        return (Fp, Hp), dims, None, m10s, hwr, hbr
    if 'm1r' in sd:
        m10_r = np.stack([np.concatenate([(sd['m1r'][r] * scale_r[r]).ravel(), sd['m0r'][r].ravel()]).astype(np.float32) for r in range(4)])
        Fp = Fp.copy()
        Fp[-4 * nb:] = m10_r[3 if is_b else 0]
        return (Fp, Hp), dims, (None if is_b else m10_r), None, hwr, hbr
    if any(s != 1.0 for s in scale_r):
        m10_r = np.stack([np.concatenate([(sd['m1'] * scale_r[r]).ravel(), sd['m0'].ravel()]).astype(np.float32) for r in range(4)])
        Fp = Fp.copy()
        Fp[-4 * nb:] = m10_r[3 if is_b else 0]
        return (Fp, Hp), dims, (None if is_b else m10_r), None, hwr, hbr
    return (Fp, Hp), dims, None, None, hwr, hbr


def main():
    a = sys.argv[1:]; out = a[0]
    aw = None; bw = None
    if '--aw' in a:
        iw = a.index('--aw'); aw_str = a[iw + 1]; a = a[:iw] + a[iw + 2:]
        if ';' in aw_str:
            aw = [[float(x) for x in grp.split(',')] for grp in aw_str.split(';')]
        else:
            aw = [float(x) for x in aw_str.split(',')]
    if '--bw' in a:
        iw = a.index('--bw'); bw = [float(x) for x in a[iw + 1].split(',')]; a = a[:iw] + a[iw + 2:]
    ia = a.index('--a'); ib = a.index('--b'); cka = a[ia + 1:ib]; ckb = a[ib + 1:]
    os.makedirs(out, exist_ok=True)
    if aw is not None and isinstance(aw[0], list) and len(aw) == len(cka):
        na = float(len(cka))
        PA = [pack16x_tk(cka[i], False, [na * aw[i][0], na * aw[i][1], na * aw[i][2], 1.0]) for i in range(len(cka))]
    elif aw is not None and len(cka) == 2:
        s0 = [2.0 * aw[0], 2.0 * aw[1], 2.0 * aw[2], 1.0]
        s1 = [2.0 * (1.0 - aw[0]), 2.0 * (1.0 - aw[1]), 2.0 * (1.0 - aw[2]), 1.0]
        PA = [pack16x_tk(cka[0], False, s0), pack16x_tk(cka[1], False, s1)]
    else:
        PA = [pack16x_tk(c, False) for c in cka]
    if bw is not None and len(bw) == len(ckb):
        nb_m = float(len(ckb))
        PB = [pack16x_tk(ckb[i], True, [1.0, 1.0, 1.0, nb_m * bw[i]]) for i in range(len(ckb))]
    else:
        PB = [pack16x_tk(c, True) for c in ckb]
    z = {'sw': SW}
    for tag, P in (('a', PA), ('b', PB)):
        z[tag + '_dims'] = np.array([d for _, d, _, _, _, _ in P], np.int32)
        for i, ((Fp, Hp), _, m10_r, m10s, hwr, hbr) in enumerate(P):
            z[f'{tag}_f{i}'] = Fp; z[f'{tag}_h{i}'] = Hp
            if m10_r is not None:
                z[f'{tag}_m10_{i}'] = m10_r
            if m10s is not None:
                z[f'{tag}_m10s_{i}'] = m10s
            if hwr is not None:
                z[f'{tag}_hwr_{i}'] = hwr
            if hbr is not None:
                z[f'{tag}_hbr_{i}'] = hbr
    c = np.load('/workspace/cx/runs/regime_clf.npz'); z.update(clf_mu=c['mu'], clf_sd=c['sd'], clf_coef=c['coef'], clf_b=c['b'])
    X = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'); xs = np.asarray(X[3][:300], np.float32)
    z['ref_x'] = xs; z['ref_a'] = np.zeros((300, 2), np.float32); z['ref_b'] = np.zeros((300, 2), np.float32)
    np.savez(os.path.join(out, 'weights.npz'), **z)
    for f in ('mgu16x_avx2.so', 'mgu16x.c'): shutil.copy(f'/workspace/cx/cmg/{f}', os.path.join(out, f))
    open(os.path.join(out, 'solution.py'), 'w').write(SOL)
    # Generate exact self-test reference using _Eng
    import ctypes as C
    lib = C.CDLL('/workspace/cx/cmg/mgu16x_avx2.so'); lib.mg_step.restype = None
    sys.path.insert(0, out); import importlib, solution as sol_mod; importlib.reload(sol_mod)
    zz = np.load(os.path.join(out, 'weights.npz'))
    for tag in ('a', 'b'):
        e = sol_mod._Eng(lib, zz, tag); z['ref_' + tag] = np.stack([e.step(x).copy() for x in xs])
    np.savez(os.path.join(out, 'weights.npz'), **z)
    with zipfile.ZipFile(out.rstrip('/') + '.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in ('solution.py', 'weights.npz', 'mgu16x_avx2.so', 'mgu16x.c'): zf.write(os.path.join(out, f), f)
    print('zip MB %.2f' % (os.path.getsize(out.rstrip('/') + '.zip') / 1e6))


if __name__ == '__main__':
    main()
