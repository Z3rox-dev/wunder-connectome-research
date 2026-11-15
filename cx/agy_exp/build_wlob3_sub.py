"""Universal submission packager for WorldLOB3Net + WorldLOB2Net(bf16-fixed) + Super-Teacher MinGRU (mgu16x).
Compiles mgu16x.c + wlob3_c.c into a single mgu16x_avx2.so (zero symbol collisions), supports:
  - --A_mg ck1.pt:w0,w1,w2 ck2.pt:w0,w1,w2   (optional Side-A MinGRU upgrade, exact RT85/RT91ab qtd decode)
  - --B_mg_swap 0:ckB0.pt 1:ckB1.pt          (optional Side-B MinGRU slot swap, preserving slot 2 LX_s96FTK15E)
  - --WA / --WB / --W                        (WorldLOB3Net and/or WorldLOB2Net models sharing 1x wlob3_fe_compute)
  - --mix_a w0,w1,w2  --mix_b w3             (per-regime runtime blend weight on WorldLOB engine vs MinGRU engine)
"""
import argparse
import ctypes as C
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import zipfile
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
import make_csub6_tkspr as M
from agy_exp.pack_wlob3 import build_fe2_tables, pack_wlob_any_model

SOLUTION_PY = '''"""Alfa Connectome submission: regime-routed WorldLOB3Net/v2 + mgu16x AVX2/F16C C inference."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import ctypes as C, subprocess, tempfile
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
_ERFC = np.vectorize(math.erfc, otypes=[np.float64])
NF = 112
WARM = 99


def _sbuf(h):
    d, H, L, nb, U, E, S, SS, HI, SX = [int(v) for v in h]
    return NF + 1 + 44 + L * H + 2 * SX * NF + 2 * NF + 176 + 6 * max(d, H) + 2 * nb + max(2 * E + 16, 4 * SS + 48, 6 * SS + 16 + 2 * HI + 32) + (d + 400) + 2 * SX * NF + 32


class _MGEng:
    def __init__(self, lib, z, tag):
        dims = z[tag + "_dims"].astype(np.int32); self.nm = len(dims)
        self.hdr = np.ascontiguousarray(dims.ravel()); P = C.POINTER(C.c_float); PH = C.POINTER(C.c_uint16)
        self.S = [np.zeros(_sbuf(h), np.float32) for h in dims]
        self.Sp = (P * self.nm)(*[s.ctypes.data_as(P) for s in self.S]); self.hp = self.hdr.ctypes.data_as(C.POINTER(C.c_int))
        self.Wf = [np.ascontiguousarray(z["%s_f%d" % (tag, i)]).copy() for i in range(self.nm)]
        self.Wh = [np.ascontiguousarray(z["%s_h%d" % (tag, i)]) for i in range(self.nm)]
        self.Wfp = (P * self.nm)(*[w.ctypes.data_as(P) for w in self.Wf]); self.Whp = (PH * self.nm)(*[w.ctypes.data_as(PH) for w in self.Wh])
        self.m10 = [(i, np.ascontiguousarray(z["%s_m10_%d" % (tag, i)], np.float32)) for i in range(self.nm) if ("%s_m10_%d" % (tag, i)) in z]
        self.m10s = [(i, np.ascontiguousarray(z["%s_m10s_%d" % (tag, i)], np.float32)) for i in range(self.nm) if ("%s_m10s_%d" % (tag, i)) in z]
        self.sw = np.ascontiguousarray(z["sw"], np.float32) if "sw" in z else None
        self.qtd = []
        if (tag + "_qtd") in z:
            for i in z[tag + "_qtd"]:
                ii = int(i); off = 112 + int(dims[ii][9])
                kcs = "%s_qcs_%d" % (tag, ii); kms = "%s_qms_%d" % (tag, ii)
                qcs = np.ascontiguousarray(z[kcs if kcs in z else "qtd_cs"], np.float32)
                qms = np.ascontiguousarray(z[kms if kms in z else "qtd_ms"], np.float32)
                self.qtd.append((ii, off, qcs, qms))
        self.pq = [np.ascontiguousarray(z["qpx_q"][r], np.float64) for r in range(4)] if "qpx_q" in z else None
        self.pqp = [q.ctypes.data_as(C.POINTER(C.c_double)) for q in self.pq] if self.pq is not None else None
        self.pa = np.ascontiguousarray(z["qpx_a1"], np.float64) if "qpx_a1" in z else None
        self.pap = self.pa.ctypes.data_as(C.POINTER(C.c_double)) if self.pa is not None else None
        self.f_sp = getattr(lib, "mg_spread", None)
        self.reg = 3 if tag == "b" else 0
        self.last_st = -1
        self.out = np.zeros(2, np.float32); self.op = self.out.ctypes.data_as(P); self.xb = np.zeros(NF, np.float32); self.xp = self.xb.ctypes.data_as(P)
        self.f = lib.mg_step; self.args = (self.nm, self.hp, self.Wfp, self.Whp, self.Sp, self.xp, self.op); self.set_reg(self.reg); self.reset()

    def set_reg(self, r):
        self.reg = r; self.last_st = -1
        for i, o, qcs, qms in self.qtd:
            w = self.Wf[i]
            for b in range(4):
                p = o + b * 357 + 4; w[p:p + 199] = qcs[r]; w[p + 320:p + 353] = qms[r, b]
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
        if self.m10s:
            if self.m10s[0][1].shape[1] == 12 and self.pqp is not None and self.f_sp is not None:
                st = self.f_sp(self.xp, self.pqp[self.reg], self.pap)
                if st != self.last_st:
                    self.last_st = st; r = self.reg
                    for i, ms in self.m10s:
                        self.Wf[i][-ms.shape[2]:] = ms[r, st]
            elif self.sw is not None and (self.reg == 0 or self.reg == 2):
                w = self.sw[self.reg]
                st = int(np.rint(np.dot(self.xb[:22], w[:22]) + w[22])) - 1
                st = 0 if st < 0 else (3 if st > 3 else st)
                if st != self.last_st:
                    self.last_st = st; r = self.reg
                    for i, ms in self.m10s:
                        self.Wf[i][-ms.shape[2]:] = ms[r, st]
        self.f(*self.args); return self.out


class _WLOB3Eng:
    def __init__(self, lib, z, tag):
        P = C.POINTER(C.c_float); PH = C.POINTER(C.c_uint16)
        dims = z[tag + "_wdims"].astype(np.int32); self.nm = len(dims)
        self.um_var = int(z[tag + "_wumvar"]) if (tag + "_wumvar") in z else 3
        self.hdr = np.ascontiguousarray(dims.ravel())
        self.dscale = np.ascontiguousarray(z[tag + "_wdscale"], np.float32)
        self.ft_d = np.ascontiguousarray(z["wlob3_ft_d"], np.float64)
        self.ft_pnl = np.ascontiguousarray(z["wlob3_ft_pnl"], np.float32)
        self.fe_s = np.zeros(448, np.float64)
        self.Wf = [np.ascontiguousarray(z["%s_wf%d" % (tag, i)], np.float32) for i in range(self.nm)]
        self.Wh = [np.ascontiguousarray(z["%s_wh%d" % (tag, i)], np.uint16) for i in range(self.nm)]
        self.S = []
        for h in dims:
            d, H, L, K = int(h[0]), int(h[1]), int(h[2]), int(h[3])
            self.S.append(np.zeros(max(16, L * H + (L * (K - 1) * d if K > 1 else 0)), np.float32))
        self.Wfp = (P * self.nm)(*[w.ctypes.data_as(P) for w in self.Wf])
        self.Whp = (PH * self.nm)(*[w.ctypes.data_as(PH) for w in self.Wh])
        self.Sp = (P * self.nm)(*[s.ctypes.data_as(P) for s in self.S])
        self.xb = np.zeros(NF, np.float32); self.out = np.zeros(2, np.float32)
        self.dsp = self.dscale.ctypes.data_as(P)
        self.ftdp = self.ft_d.ctypes.data_as(C.POINTER(C.c_double))
        self.ftpnlp = self.ft_pnl.ctypes.data_as(P)
        self.fesp = self.fe_s.ctypes.data_as(C.POINTER(C.c_double))
        self.hp = self.hdr.ctypes.data_as(C.POINTER(C.c_int32))
        self.xp = self.xb.ctypes.data_as(P); self.op = self.out.ctypes.data_as(P)
        self.f = lib.wlob3_step
        self.reg = 3 if tag == "b" else 0
        self.reset()

    def set_reg(self, r):
        self.reg = int(r)

    def reset(self):
        self.fe_s.fill(0.0); self.fe_s[0] = 1.0
        for s in self.S: s.fill(0.0)

    def step(self, x):
        self.xb[:] = x
        self.f(self.nm, self.reg, self.um_var, self.dsp, self.ftdp, self.ftpnlp, self.fesp, self.hp, self.Wfp, self.Whp, self.Sp, self.xp, self.op)
        return self.out


class _SideEng:
    def __init__(self, lib, z, tag, shared_wl=None):
        if (tag + "_mix") in z:
            ma = np.asarray(z[tag + "_mix"], dtype=np.float32).ravel()
            self.mix_arr = ma if ma.size == 4 else np.full(4, float(ma[0]), dtype=np.float32)
        else:
            self.mix_arr = np.zeros(4, dtype=np.float32)
        regs = (3,) if tag == "b" else ((0,) if tag == "a0" else (0, 1, 2))
        need_mg = ((tag + "_dims") in z) and any(self.mix_arr[r] < 1.0 - 1e-7 for r in regs)
        has_wl_key = ((tag + "_wdims") in z) or ("w_wdims" in z)
        need_wl = has_wl_key and any(self.mix_arr[r] > 1e-7 for r in regs)
        self.mg = _MGEng(lib, z, tag) if need_mg else None
        if need_wl:
            if (tag + "_wdims") in z:
                self.wl = _WLOB3Eng(lib, z, tag)
            elif shared_wl is not None:
                self.wl = shared_wl
            else:
                self.wl = _WLOB3Eng(lib, z, "w")
        else:
            self.wl = None
        self.out = np.zeros(2, np.float32)
        self.cur_mix = float(self.mix_arr[3 if tag == "b" else 0])

    def set_reg(self, r):
        self.cur_mix = float(self.mix_arr[int(r)])
        if self.mg is not None: self.mg.set_reg(r)
        if self.wl is not None: self.wl.set_reg(r)

    def reset(self):
        if self.mg is not None: self.mg.reset()
        if self.wl is not None: self.wl.reset()

    def step(self, x):
        m = self.cur_mix
        if self.mg is not None and self.wl is not None:
            if m <= 1e-7:
                return self.mg.step(x)
            if m >= 1.0 - 1e-7:
                return self.wl.step(x)
            ym = self.mg.step(x); yw = self.wl.step(x)
            self.out[0] = (1.0 - m) * ym[0] + m * yw[0]
            self.out[1] = (1.0 - m) * ym[1] + m * yw[1]
            return self.out
        if self.wl is not None:
            return self.wl.step(x)
        return self.mg.step(x)


def _init_lib(l):
    l.mg_step.restype = None
    if hasattr(l, "mg_spread"): l.mg_spread.restype = C.c_int
    l.wlob3_step.restype = None


def _selftest_reg(e, tag):
    if tag == "b":
        return 3
    if tag == "a0":
        return 0
    for r in (1, 2, 0):
        if 1e-7 < e.mix_arr[r] < 1.0 - 1e-7:
            return r
    for r in (0, 1, 2):
        if e.mix_arr[r] > 1e-7:
            return r
    return 0


def _active_tags(z):
    return tuple(
        t for t in ("a0", "a", "b")
        if ((t + "_dims") in z or (t + "_wdims") in z or ((t + "_mix") in z and "w_wdims" in z))
    )


def _selftest(lib, z):
    try:
        for tag in _active_tags(z):
            e = _SideEng(lib, z, tag)
            e.set_reg(_selftest_reg(e, tag))
            e.reset()
            out = np.stack([e.step(x).copy() for x in z["ref_x"]])
            if not (np.isfinite(out).all() and np.abs(out - z["ref_" + tag]).max() < 5e-3):
                return False
        return True
    except Exception:
        return False


class PredictionModel:
    def __init__(self):
        z = np.load(HERE / "weights.npz"); self._tmp = tempfile.mkdtemp(prefix="wlob3_"); lib = None
        for so in [HERE / "mgu16x_avx2.so"]:
            try:
                l = C.CDLL(str(so)); _init_lib(l)
                if _selftest(l, z):
                    lib = l; break
                if hasattr(l, "mg_q8_reset"): l.mg_q8_reset()
                if hasattr(l, "wlob3_q8_reset"): l.wlob3_q8_reset()
            except Exception:
                pass
        if lib is None:
            so = Path(self._tmp) / "mgu16x.so"
            subprocess.run(["gcc", "-O3", "-mavx2", "-mfma", "-mf16c", "-ffast-math", "-shared", "-fPIC", "-o", str(so), str(HERE / "mgu16x.c"), str(HERE / "wlob3_c.c"), "-lm"], capture_output=True, timeout=180)
            l = C.CDLL(str(so)); _init_lib(l)
            if not _selftest(l, z):
                raise RuntimeError("C kernel self-test failed")
            lib = l
        if hasattr(lib, "mg_q8_reset"): lib.mg_q8_reset()
        if hasattr(lib, "wlob3_q8_reset"): lib.wlob3_q8_reset()
        shared_wl = _WLOB3Eng(lib, z, "w") if ("w_wdims" in z) else None
        has_a0 = "a0" in _active_tags(z)
        self.A0 = _SideEng(lib, z, "a0", shared_wl=shared_wl) if has_a0 else None
        self.A = _SideEng(lib, z, "a", shared_wl=shared_wl)
        self.B = _SideEng(lib, z, "b", shared_wl=shared_wl)
        self.mu = z["clf_mu"].astype(np.float64); self.sd = z["clf_sd"].astype(np.float64); self.cw = z["clf_coef"].astype(np.float64); self.cb = z["clf_b"].astype(np.float64)
        self.seq = None
        self.rt_wq = np.ascontiguousarray(z["rt_wq"], np.float64) if "rt_wq" in z else None
        self.rt_VA = np.ascontiguousarray(z["rt_VA"], np.float64) if "rt_VA" in z else None

    def _start(self):
        if self.A0 is not None: self.A0.reset()
        self.A.reset(); self.B.reset(); self.eng = None; self.n = 0; self.prev = None; self.buf = []
        self.s1 = np.zeros(NF); self.s2 = np.zeros(NF); self.sad = np.zeros(NF); self.sch = np.zeros(NF)

    def _exact_reg(self):
        try:
            if self.rt_wq is None or len(self.buf) < 50: return None
            xb = np.nan_to_num(np.asarray(self.buf, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            res = np.zeros(4)
            for bb, a in enumerate((22, 33, 74, 85)):
                P = 0.5 * _ERFC(-xb[:, a:a + 11] * 0.7071067811865476).astype(np.float64) * 99.0
                j = np.clip(np.floor(P), 0, 98).astype(np.int64); fr = P - j
                for rr in range(4):
                    q = self.rt_wq[rr]
                    n = (q[j] + fr * (q[j + 1] - q[j])) @ self.rt_VA[bb]
                    res[rr] += np.abs(n - np.rint(n)).mean() / 4.0
            o = np.argsort(res); b0, b1 = float(res[o[0]]), float(res[o[1]])
            if np.isfinite(res).all() and b0 < 0.10 and b1 >= 3.0 * b0: return int(o[0])
        except Exception:
            pass
        return None

    def _decide(self):
        n = max(self.n, 1); nd = max(self.n - 1, 1); m = self.s1 / n; v = np.maximum(self.s2 / n - m * m, 0.0)
        f = np.concatenate([m, np.sqrt(v), self.sad / nd, self.sch / nd]); lg = ((f - self.mu) / self.sd) @ self.cw.T + self.cb
        reg = int(np.argmax(lg)) if np.isfinite(lg).all() else 0
        ex = self._exact_reg()
        if ex is not None: reg = ex
        if reg == 3:
            self.B.set_reg(3); return self.B
        if reg == 0 and self.A0 is not None:
            self.A0.set_reg(0); return self.A0
        self.A.set_reg(reg); return self.A

    def predict(self, data_point):
        if data_point.seq_ix != self.seq:
            self.seq = data_point.seq_ix; self._start()
        x = data_point.state
        if self.eng is None:
            xs = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            self.s1 += xs; self.s2 += xs * xs
            if self.prev is not None:
                dd = np.abs(xs - self.prev); self.sad += dd; self.sch += (dd > 1e-6)
            self.prev = xs; self.n += 1
            self.buf.append(np.array(x, dtype=np.float32))
            if self.n >= WARM or data_point.need_prediction:
                self.eng = self._decide()
            if self.eng is None:
                return None
            for xb in self.buf:
                y = self.eng.step(xb)
            self.buf = []
            return y.copy() if data_point.need_prediction else None
        y = self.eng.step(x)
        return y.copy() if data_point.need_prediction else None
'''

QT = {}


def _qtables():
    if not QT:
        q = torch.load('/workspace/cx/runs/qtd.pt', map_location='cpu', weights_only=False)
        sl = torch.exp(q['L'].double())
        cum = torch.cat([torch.zeros(4, 1, dtype=torch.float64), torch.cumsum(sl, 1)], 1)
        A = q['A'].double()
        sc = torch.maximum(q['iqr'], 2 * q['dsc']).double()
        dsc = q['dsc'].double()
        cumc = cum - cum[:, 49:50]
        medc = q['med'].double() - cum[:, 49][:, None, None] * A.sum(1)[None]
        QT.update(
            sl=sl, cumc=cumc, A=A, medc=medc, sc=sc, dsc=dsc,
            cs=torch.cat([cumc, sl], 1).float().numpy(),
            ms=torch.cat([medc, sc, dsc], 2).float().numpy(),
        )
    return QT


def _is_qtd(ck):
    return bool(ck['cfg'].get('qtd')) or (ck['cfg'].get('unmix') == 1 and 'feat.um.W0' not in ck['sd'])


def _pack_mg_any(path, is_b, scale=1.0):
    ck = torch.load(path, weights_only=False, map_location='cpu')
    if not _is_qtd(ck):
        return M.pack16x_tk(path, is_b, scale), False
    t = _qtables()
    sd = dict(ck['sd'])
    for i in range(4):
        sd.update({
            f'feat.um.cum{i}': t['cumc'][0], f'feat.um.sl{i}': t['sl'][0], f'feat.um.W{i}': t['A'][i],
            f'feat.um.mu{i}': t['medc'][0, i], f'feat.um.sd{i}': t['sc'][0, i], f'feat.um.dsd{i}': t['dsc'][0, i]
        })
    ck2 = dict(ck)
    ck2['sd'] = sd
    ck2['cfg'] = {k: v for k, v in ck['cfg'].items() if k != 'qtd'}
    tmp = os.path.join(tempfile.mkdtemp(), os.path.basename(path))
    torch.save(ck2, tmp)
    res = M.pack16x_tk(tmp, is_b, scale)
    os.remove(tmp)
    (Fp, Hp), dims = res[0], res[1]
    Fp = Fp.copy()
    SX = int(dims[9])
    for b in range(4):
        p = 112 + SX + b * 357
        assert int(Fp[p]) == (22, 33, 74, 85)[b] and int(Fp[p + 1]) == 80, (Fp[p], Fp[p + 1])
        Fp[p + 1] = 0.0
    return ((Fp, Hp),) + tuple(res[1:]), True


def _parse_mix(mstr, is_b):
    vals = [float(v) for v in str(mstr).split(',')]
    if len(vals) == 1:
        return np.full(4, vals[0], dtype=np.float32)
    if len(vals) == 3 and not is_b:
        return np.array([vals[0], vals[1], vals[2], 0.0], dtype=np.float32)
    assert len(vals) == 4, f"Expected 1, 3, or 4 floats for mix, got {mstr}"
    return np.asarray(vals, dtype=np.float32)


def parse_wlob_specs(specs, is_b):
    pks = []
    dscale_ref = None
    um_var_ref = 3
    for sp in specs:
        ck_path, wstr = sp.split(':')
        ws = [float(v) for v in wstr.split(',')]
        if is_b:
            mw = (ws[0], ws[0], ws[0], ws[0])
        elif len(ws) == 1:
            mw = (ws[0], ws[0], ws[0], 0.0)
        elif len(ws) == 3:
            mw = (ws[0], ws[1], ws[2], 0.0)
        else:
            mw = tuple(ws[:4])
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        ds = np.asarray(ck['dscale'], dtype=np.float32)
        um_var_ref = int(ck['cfg'].get('um_var', 3))
        if dscale_ref is None:
            dscale_ref = ds
        pks.append(pack_wlob_any_model(ck['sd'], ck['cfg'], mw_by_reg=mw, fp16_spatial=0))
    return dscale_ref, um_var_ref, pks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('outdir')
    ap.add_argument('zip_path')
    ap.add_argument('--base_zip', default='/workspace/submission_RT91ab_teachAB_F2_int8.zip')
    ap.add_argument('--A_mg', nargs='*', default=[], help='Optional Side-A MinGRU specs ck.pt:w0,w1,w2')
    ap.add_argument('--B_mg_swap', nargs='*', default=[], help='Optional Side-B MinGRU swaps IDX:ck.pt')
    ap.add_argument('--W', nargs='*', default=[], help='Shared WorldLOB3/v2 pool specs ck.pt:w0,w1,w2,w3')
    ap.add_argument('--WA0', nargs='*', default=[])
    ap.add_argument('--WA', nargs='*', default=[])
    ap.add_argument('--WB', nargs='*', default=[])
    ap.add_argument('--mix_a0', default='0.0')
    ap.add_argument('--mix_a', default='0.0')
    ap.add_argument('--mix_b', default='0.0')
    ap.add_argument('--mg_b_keep', default='all')
    ap.add_argument('--keep_base_a0', type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    with zipfile.ZipFile(args.base_zip) as zf:
        z = dict(np.load(io.BytesIO(zf.read('weights.npz'))))
        mg_c = (
            zf.read('mgu16x.c').decode()
            .replace('(float)W[(long)r * cols + c]', '_cvtsh_ss(W[(long)r * cols + c])')
            .replace('(float)w[c]', '_cvtsh_ss(w[c])')
            .replace('_Float16', 'uint16_t')
        )

    if not args.WA0 and not args.keep_base_a0:
        for k in [k for k in list(z.keys()) if k.startswith('a0_') or k == 'ref_a0']:
            z.pop(k, None)

    if args.A_mg:
        cks = [sp.split(':')[0] for sp in args.A_mg]
        Wl = [[float(v) for v in sp.split(':')[1].split(',')] for sp in args.A_mg]
        n = len(cks)
        for q in range(3):
            assert abs(sum(w[q] for w in Wl) - 1.0) < 1e-6, ('A_mg regime weights must sum to 1', q)
        PQ = [_pack_mg_any(cks[i], False, [n * Wl[i][0], n * Wl[i][1], n * Wl[i][2], 1.0]) for i in range(n)]
        P = [p for p, _ in PQ]
        qi = [i for i, (_, q) in enumerate(PQ) if q]
        for k in [k for k in list(z.keys()) if k.startswith('a_')]:
            z.pop(k, None)
        z['a_dims'] = np.array([d for _, d, _, _, _, _ in P], np.int32)
        for i, ((Fp, Hp), _, m10_r, m10s, hwr, hbr) in enumerate(P):
            z[f'a_f{i}'] = Fp
            z[f'a_h{i}'] = Hp
            if m10_r is not None:
                z[f'a_m10_{i}'] = m10_r
            if m10s is not None:
                z[f'a_m10s_{i}'] = m10s
            assert hwr is None and hbr is None
        if qi:
            z['a_qtd'] = np.array(qi, np.int32)
            z['qtd_cs'] = _qtables()['cs']
            z['qtd_ms'] = _qtables()['ms']
        print('Replaced A_mg:', cks, Wl, 'qtd:', qi)

    if args.B_mg_swap:
        b_qtd_set = set(int(v) for v in z.get('b_qtd', []))
        for sp in args.B_mg_swap:
            j_s, ck = sp.split(':', 1)
            j = int(j_s)
            ((Fp, Hp), d, m10_r, m10s, hwr, hbr), is_q = _pack_mg_any(ck, True)
            assert hwr is None and hbr is None
            assert list(d) == z['b_dims'][j].tolist(), (d, z['b_dims'][j])
            z[f'b_f{j}'] = Fp
            z[f'b_h{j}'] = Hp
            z.pop(f'b_m10_{j}', None)
            z.pop(f'b_m10s_{j}', None)
            if m10_r is not None:
                z[f'b_m10_{j}'] = m10_r
            if m10s is not None:
                z[f'b_m10s_{j}'] = m10s
            if is_q:
                b_qtd_set.add(j)
            else:
                b_qtd_set.discard(j)
            print('Replaced B_mg slot', j, ck, 'qtd:', is_q)
        if b_qtd_set:
            z['b_qtd'] = np.array(sorted(b_qtd_set), np.int32)
            z['qtd_cs'] = _qtables()['cs']
            z['qtd_ms'] = _qtables()['ms']
        else:
            z.pop('b_qtd', None)

    if args.mg_b_keep != 'all' and 'b_dims' in z:
        keep_idx = [int(v) for v in args.mg_b_keep.split(',') if v.strip()]
        old_n = len(z['b_dims'])
        z['b_dims'] = np.ascontiguousarray(z['b_dims'][keep_idx])
        new_f = [z[f'b_f{i}'] for i in keep_idx]
        new_h = [z[f'b_h{i}'] for i in keep_idx]
        for i in range(old_n):
            z.pop(f'b_f{i}', None)
            z.pop(f'b_h{i}', None)
            z.pop(f'b_m10_{i}', None)
            z.pop(f'b_m10s_{i}', None)
        for j, (wf, wh) in enumerate(zip(new_f, new_h)):
            z[f'b_f{j}'] = wf
            z[f'b_h{j}'] = wh

    wlob3_c = open('/workspace/cx/agy_exp/wlob3_c.c').read()
    open(os.path.join(args.outdir, 'mgu16x.c'), 'w').write(mg_c)
    open(os.path.join(args.outdir, 'wlob3_c.c'), 'w').write(wlob3_c)
    open(os.path.join(args.outdir, 'solution.py'), 'w').write(SOLUTION_PY)

    so_path = os.path.join(args.outdir, 'mgu16x_avx2.so')
    subprocess.run(
        ['gcc', '-O3', '-mavx2', '-mfma', '-mf16c', '-ffast-math', '-shared', '-fPIC', '-o', so_path,
         os.path.join(args.outdir, 'mgu16x.c'), os.path.join(args.outdir, 'wlob3_c.c'), '-lm'],
        check=True
    )

    ft_d, ft_pnl = build_fe2_tables()
    z['wlob3_ft_d'] = ft_d
    z['wlob3_ft_pnl'] = ft_pnl
    if os.path.exists('/workspace/submission_RT97_exactrouter_int8.zip'):
        with zipfile.ZipFile('/workspace/submission_RT97_exactrouter_int8.zip') as zrt:
            z97 = np.load(io.BytesIO(zrt.read('weights.npz')))
            z['rt_wq'] = z97['rt_wq']
            z['rt_VA'] = z97['rt_VA']
    else:
        qv4 = torch.load('/workspace/cx/runs/qtd_v4_sym.pt', map_location='cpu', weights_only=False)
        q0 = torch.load('/workspace/cx/runs/qtd.pt', map_location='cpu', weights_only=False)
        sl4 = torch.exp(qv4['L'].double())
        z['rt_wq'] = (torch.cat([torch.zeros(4, 1, dtype=torch.float64), torch.cumsum(sl4, 1)], 1).numpy() + np.asarray(qv4['c0'], dtype=np.float64)[:, None])
        z['rt_VA'] = q0['A'].double().numpy()

    if args.W:
        ds, umv, pks = parse_wlob_specs(args.W, False)
        z['w_wumvar'] = np.int32(umv)
        z['w_wdscale'] = ds
        z['w_wdims'] = np.stack([p[0] for p in pks]).astype(np.int32)
        for i, (_, wf, wh) in enumerate(pks):
            z[f'w_wf{i}'] = wf
            z[f'w_wh{i}'] = wh
        for tag, mix_s, is_b in [('a0', args.mix_a0, False), ('a', args.mix_a, False), ('b', args.mix_b, True)]:
            if tag == 'a0' and not args.keep_base_a0 and float(str(mix_s).split(',')[0]) <= 1e-7:
                continue
            mix_arr = _parse_mix(mix_s, is_b)
            z[f'{tag}_mix'] = mix_arr
            regs_used = [3] if is_b else ([0] if tag == 'a0' else [0, 1, 2])
            if all(mix_arr[r] >= 1.0 - 1e-7 for r in regs_used):
                for k in [k for k in list(z.keys()) if k.startswith(f'{tag}_') and not k.startswith((f'{tag}_w', f'{tag}_mix'))]:
                    z.pop(k, None)

    for tag, specs, mix_s, is_b in [
        ('a0', args.WA0, args.mix_a0, False),
        ('a', args.WA, args.mix_a, False),
        ('b', args.WB, args.mix_b, True),
    ]:
        if specs:
            mix_arr = _parse_mix(mix_s, is_b)
            ds, umv, pks = parse_wlob_specs(specs, is_b)
            z[f'{tag}_mix'] = mix_arr
            z[f'{tag}_wumvar'] = np.int32(umv)
            z[f'{tag}_wdscale'] = ds
            z[f'{tag}_wdims'] = np.stack([p[0] for p in pks]).astype(np.int32)
            for i, (_, wf, wh) in enumerate(pks):
                z[f'{tag}_wf{i}'] = wf
                z[f'{tag}_wh{i}'] = wh
            regs_used = [3] if is_b else ([0] if tag == 'a0' else [0, 1, 2])
            if all(mix_arr[r] >= 1.0 - 1e-7 for r in regs_used):
                for k in [k for k in list(z.keys()) if k.startswith(f'{tag}_') and not k.startswith((f'{tag}_w', f'{tag}_mix'))]:
                    z.pop(k, None)

    spec = importlib.util.spec_from_file_location('sol', os.path.join(args.outdir, 'solution.py'))
    sol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sol)
    lib = C.CDLL(so_path)
    sol._init_lib(lib)

    tags = sol._active_tags(z)
    for tag in tags:
        e = sol._SideEng(lib, z, tag)
        e.set_reg(sol._selftest_reg(e, tag))
        e.reset()
        z['ref_' + tag] = np.stack([e.step(x).copy() for x in z['ref_x']]).astype(np.float32)
        if hasattr(lib, 'mg_q8_reset'): lib.mg_q8_reset()
        if hasattr(lib, 'wlob3_q8_reset'): lib.wlob3_q8_reset()

    np.savez_compressed(os.path.join(args.outdir, 'weights.npz'), **z)
    ok = sol._selftest(lib, dict(np.load(os.path.join(args.outdir, 'weights.npz'))))
    assert ok, 'Self-test failed!'

    with zipfile.ZipFile(args.zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zout:
        for fn in ('solution.py', 'weights.npz', 'mgu16x.c', 'wlob3_c.c', 'mgu16x_avx2.so'):
            zout.write(os.path.join(args.outdir, fn), arcname=fn)
    mb_sz = os.path.getsize(args.zip_path) / (1024 * 1024)
    print(f'BUILT {args.zip_path} ({mb_sz:.2f} MB) tags={tags} selftest={ok}')
    assert mb_sz < 20.0, f'Zip exceeds 20 MB limit: {mb_sz:.2f} MB'


if __name__ == '__main__':
    main()
