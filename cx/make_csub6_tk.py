"""REGIME-ROUTED package with the mgu16x kernel + per-regime tick-bin readout support (m1r/m0r):
set A (small-tick regimes 0, 1, 2) and set B (large tick regime 3) of streaming minGRU nets.
Both sets run on the 99 warm-up rows; a logistic classifier on warm-up statistics (runs/regime_clf.npz) decides the regime (0, 1, 2, or 3);
for any tick-head model in set A, its (m1, m0) readout slice in Wf is switched in-place to regime r at row 99 (zero per-row cost);
for any tick-head model in set B, its (m1, m0) readout slice is pre-packed with regime 3.
usage: python make_csub6_tk.py <out_dir> --a ck1 ck2 ... --b ck3 ck4 ..."""
import sys, os, shutil, zipfile, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/cx/cmg')
from pack import pack16x, CMinGRU16X

SOL = r'''"""Alfa Connectome submission: regime-routed averages of streaming minGRU networks, evaluated row by row by a small C kernel
(AVX2/F16C, half-precision weights) through ctypes. Two model sets (small-tick regimes / large-tick regime) both run on the 99 warm-up
rows; a logistic classifier on warm-up statistics picks the regime; the sequence then continues with the matching set only.
Every engine is self-tested against stored reference outputs (shipped .so, else a runtime gcc build)."""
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
    return NF + 1 + 44 + L * H + 2 * SX * NF + 2 * NF + 176 + 6 * max(d, H) + 2 * nb + max(2 * E + 16, 4 * SS + 48, 6 * SS + 16 + 2 * HI + 32) + (d + 400) + 2 * SX * NF + 32


class _Eng:
    def __init__(self, lib, z, tag):
        dims = z[tag + "_dims"].astype(np.int32); self.nm = len(dims)
        self.hdr = np.ascontiguousarray(dims.ravel()); P = C.POINTER(C.c_float); PH = C.POINTER(C.c_uint16)
        self.S = [np.zeros(_sbuf(h), np.float32) for h in dims]
        self.Sp = (P * self.nm)(*[s.ctypes.data_as(P) for s in self.S]); self.hp = self.hdr.ctypes.data_as(C.POINTER(C.c_int))
        self.Wf = [np.ascontiguousarray(z["%s_f%d" % (tag, i)]).copy() for i in range(self.nm)]; self.Wh = [np.ascontiguousarray(z["%s_h%d" % (tag, i)]) for i in range(self.nm)]
        self.Wfp = (P * self.nm)(*[w.ctypes.data_as(P) for w in self.Wf]); self.Whp = (PH * self.nm)(*[w.ctypes.data_as(PH) for w in self.Wh])
        self.m10 = [(i, np.ascontiguousarray(z["%s_m10_%d" % (tag, i)], np.float32)) for i in range(self.nm) if ("%s_m10_%d" % (tag, i)) in z]
        self.out = np.zeros(2, np.float32); self.op = self.out.ctypes.data_as(P); self.xb = np.zeros(NF, np.float32); self.xp = self.xb.ctypes.data_as(P)
        self.f = lib.mg_step; self.args = (self.nm, self.hp, self.Wfp, self.Whp, self.Sp, self.xp, self.op); self.reset()

    def set_reg(self, r):
        for i, m in self.m10:
            self.Wf[i][-m.shape[1]:] = m[r]

    def reset(self):
        for s in self.S:
            s[:] = 0.0; s[NF] = 1.0

    def step(self, x):
        self.xb[:] = x; self.f(*self.args); return self.out


def _flags():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("flags"):
                return set(line.split(":", 1)[1].split())
    except Exception:
        pass
    return set()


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
        return reg == 3        # True -> large-tick set B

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


def pack16x_tk(path, is_b=False, scale_r=None):
    (Fp, Hp), dims = pack16x(path)
    ck = torch.load(path, weights_only=False, map_location='cpu')
    sd = {k: v.double().numpy() for k, v in ck['sd'].items()}
    nb = int(dims[3])
    if scale_r is None:
        scale_r = [1.0, 1.0, 1.0, 1.0]
    if 'm1r' in sd:
        m10_r = np.stack([np.concatenate([(sd['m1r'][r] * scale_r[r]).ravel(), sd['m0r'][r].ravel()]).astype(np.float32) for r in range(4)])
        Fp = Fp.copy()
        Fp[-4 * nb:] = m10_r[3 if is_b else 0]
        return (Fp, Hp), dims, (None if is_b else m10_r)
    if any(s != 1.0 for s in scale_r):
        m10_r = np.stack([np.concatenate([(sd['m1'] * scale_r[r]).ravel(), sd['m0'].ravel()]).astype(np.float32) for r in range(4)])
        Fp = Fp.copy()
        Fp[-4 * nb:] = m10_r[3 if is_b else 0]
        return (Fp, Hp), dims, (None if is_b else m10_r)
    return (Fp, Hp), dims, None


def main():
    a = sys.argv[1:]; out = a[0]
    aw = None
    if '--aw' in a:
        iw = a.index('--aw'); aw = [float(x) for x in a[iw + 1].split(',')]; a = a[:iw] + a[iw + 2:]
    ia = a.index('--a'); ib = a.index('--b'); cka = a[ia + 1:ib]; ckb = a[ib + 1:]
    os.makedirs(out, exist_ok=True)
    if aw is not None and len(cka) == 2:
        s0 = [2.0 * aw[0], 2.0 * aw[1], 2.0 * aw[2], 1.0]
        s1 = [2.0 * (1.0 - aw[0]), 2.0 * (1.0 - aw[1]), 2.0 * (1.0 - aw[2]), 1.0]
        PA = [pack16x_tk(cka[0], False, s0), pack16x_tk(cka[1], False, s1)]
    else:
        PA = [pack16x_tk(c, False) for c in cka]
    PB = [pack16x_tk(c, True) for c in ckb]
    z = {}
    for tag, P in (('a', PA), ('b', PB)):
        z[tag + '_dims'] = np.array([d for _, d, _ in P], np.int32)
        for i, ((Fp, Hp), _, m10_r) in enumerate(P):
            z[f'{tag}_f{i}'] = Fp; z[f'{tag}_h{i}'] = Hp
            if m10_r is not None:
                z[f'{tag}_m10_{i}'] = m10_r
    X = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'); xs = np.asarray(X[3][:300], np.float32)
    for tag, P in (('a', PA), ('b', PB)):
        e = CMinGRU16X('/workspace/cx/cmg/mgu16x_avx2.so', [p[:2] for p in P]); e.reset(); z['ref_' + tag] = np.stack([e.step(x).copy() for x in xs])
    z['ref_x'] = xs
    c = np.load('/workspace/cx/runs/regime_clf.npz'); z.update(clf_mu=c['mu'], clf_sd=c['sd'], clf_coef=c['coef'], clf_b=c['b'])
    np.savez(os.path.join(out, 'weights.npz'), **z)
    open(os.path.join(out, 'solution.py'), 'w').write(SOL)
    for f in ('mgu16x_avx2.so', 'mgu16x.c'): shutil.copy(f'/workspace/cx/cmg/{f}', os.path.join(out, f))
    with zipfile.ZipFile(out.rstrip('/') + '.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in ('solution.py', 'weights.npz', 'mgu16x_avx2.so', 'mgu16x.c'): zf.write(os.path.join(out, f), f)
    print('zip MB %.2f' % (os.path.getsize(out.rstrip('/') + '.zip') / 1e6))


if __name__ == '__main__':
    main()

