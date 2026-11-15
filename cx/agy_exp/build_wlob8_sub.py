"""Build regime-routed hybrid WorldLOB8 + WorldLOB5/4/3/2 + mgu16x submission zip."""
import argparse
import ctypes as C
import importlib.util
import io
import os
import subprocess
import sys
import zipfile
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
from agy_exp.build_wlob4_sub import (
    _pack_mg_any,
    _parse_mix,
    _parse_qmix,
    _qtables,
    _upgrade_mgu16x_vnni,
)
from agy_exp.pack_wlob8 import (
    build_fe8_tables,
    merge_dscale5,
    pack_wlob8_any_model,
)

SOLUTION_PY = r'''"""Alfa Connectome submission: regime-routed WorldLOB8/5/4/3/2 + mgu16x AVX-512 VNNI / AVX2 C inference."""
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
    return NF + 1 + 44 + L * H + 2 * SX * NF + 7 * d + 2 * NF + 176 + 6 * max(d, H) + 2 * nb + max(2 * E + 16, 4 * SS + 48, 6 * SS + 16 + 2 * HI + 32) + (8 * d + 400) + 2 * SX * NF + 64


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


def _norm_dscale5(raw):
    arr = np.asarray(raw, dtype=np.float32)
    if arr.shape == (5, NF) or arr.shape == (5 * NF,):
        return np.ascontiguousarray(arr.reshape(5, NF), dtype=np.float32)
    if arr.shape == (4, NF) or arr.shape == (4 * NF,):
        a4 = arr.reshape(4, NF)
        return np.ascontiguousarray(np.vstack([a4, a4[:1]]), dtype=np.float32)
    if arr.shape == (NF,):
        return np.ascontiguousarray(np.broadcast_to(arr, (5, NF)).copy(), dtype=np.float32)
    return np.ascontiguousarray(arr.reshape(-1, NF)[:5], dtype=np.float32)


class _WLOB8Eng:
    def __init__(self, lib, z, tag):
        P = C.POINTER(C.c_float); PH = C.POINTER(C.c_uint16)
        dims = z[tag + "_wdims"].astype(np.int32); self.nm = len(dims)
        self.um_var = int(z[tag + "_wumvar"]) if (tag + "_wumvar") in z else 3
        self.hdr = np.ascontiguousarray(dims.ravel())
        self.dscale = _norm_dscale5(z[tag + "_wdscale"])
        self.ft_d = np.ascontiguousarray(z["wlob8_ft_d"], np.float64)
        self.ft_pnl = np.ascontiguousarray(z["wlob8_ft_pnl"], np.float32)
        self.fe_s = np.zeros(1024, np.float64)
        self.Wf = [np.ascontiguousarray(z["%s_wf%d" % (tag, i)], np.float32) for i in range(self.nm)]
        self.Wh = [np.ascontiguousarray(z["%s_wh%d" % (tag, i)], np.uint16) for i in range(self.nm)]
        self.S = []
        for h in dims:
            d, H_st, L, K = int(h[0]), int(h[1]), int(h[2]), int(h[3])
            self.S.append(np.zeros(max(16, L * H_st + (L * (K - 1) * d if K > 1 else 0)), np.float32))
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
        self.f = lib.wlob8_step
        self.reg = 3 if tag == "b" else 0
        self.reset()

    def set_reg(self, r):
        self.reg = int(r)

    def reset(self):
        self.fe_s.fill(0.0); self.fe_s[0] = 1.0
        for s in self.S: s.fill(0.0)

    def step(self, x):
        self.xb[:] = x
        self.f(self.nm, self.reg, self.um_var, self.dsp, self.ftdp, self.ftpnlp, self.fesp, self.hp, self.Wfp, self.Whp, self.Sp, self.xp, self.op, 0)
        return self.out

    def step_warm(self, x):
        self.xb[:] = x
        self.f(self.nm, self.reg, self.um_var, self.dsp, self.ftdp, self.ftpnlp, self.fesp, self.hp, self.Wfp, self.Whp, self.Sp, self.xp, self.op, 1)


class _SideEng:
    def __init__(self, lib, z, tag, shared_wl=None):
        if (tag + "_mix") in z:
            ma = np.asarray(z[tag + "_mix"], dtype=np.float32).ravel()
            self.mix_arr = ma if ma.size == 4 else np.full(4, float(ma[0]), dtype=np.float32)
        else:
            self.mix_arr = np.zeros(4, dtype=np.float32)
        self.qmix = np.asarray(z[tag + "_qmix"], dtype=np.float32) if (tag + "_qmix") in z else None
        regs = (3,) if tag == "b" else ((0,) if tag == "a0" else (0, 1, 2))
        if self.qmix is not None:
            need_mg = ((tag + "_dims") in z) and any(float(self.qmix[r, :3].min()) < 1.0 - 1e-7 for r in regs)
            need_wl_m = any(float(self.qmix[r, :3].max()) > 1e-7 for r in regs)
        else:
            need_mg = ((tag + "_dims") in z) and any(self.mix_arr[r] < 1.0 - 1e-7 for r in regs)
            need_wl_m = any(self.mix_arr[r] > 1e-7 for r in regs)
        has_wl_key = ((tag + "_wdims") in z) or ("w_wdims" in z)
        need_wl = has_wl_key and need_wl_m
        self.mg = _MGEng(lib, z, tag) if need_mg else None
        if need_wl:
            if (tag + "_wdims") in z:
                self.wl = _WLOB8Eng(lib, z, tag)
            elif shared_wl is not None:
                self.wl = shared_wl
            else:
                self.wl = _WLOB8Eng(lib, z, "w")
        else:
            self.wl = None
        self.out = np.zeros(2, np.float32)
        r_init = 3 if tag == "b" else 0
        self.reg = r_init
        self.cur_mix = float(self.mix_arr[r_init])
        self.cur_qm = self.qmix[r_init] if self.qmix is not None else None

    def set_reg(self, r):
        ri = int(r)
        self.reg = ri
        self.cur_mix = float(self.mix_arr[ri])
        self.cur_qm = self.qmix[ri] if self.qmix is not None else None
        if self.mg is not None: self.mg.set_reg(ri)
        if self.wl is not None: self.wl.set_reg(ri)

    def reset(self):
        if self.mg is not None: self.mg.reset()
        if self.wl is not None: self.wl.reset()

    def step_warm(self, x):
        if self.mg is not None and self.wl is not None:
            qm = self.cur_qm
            if qm is None:
                m = self.cur_mix
                if m <= 1e-7:
                    self.mg.step(x); return
                if m >= 1.0 - 1e-7:
                    self.wl.step_warm(x); return
                self.mg.step(x); self.wl.step_warm(x); return
            w0, w300, w1000 = float(qm[0]), float(qm[1]), float(qm[2])
            if w0 <= 1e-7 and w300 <= 1e-7 and w1000 <= 1e-7:
                self.mg.step(x); return
            if w0 >= 1.0 - 1e-7 and w300 >= 1.0 - 1e-7 and w1000 >= 1.0 - 1e-7:
                self.wl.step_warm(x); return
            self.mg.step(x); self.wl.step_warm(x); return
        if self.wl is not None:
            self.wl.step_warm(x); return
        self.mg.step(x)

    def step(self, x):
        if self.mg is not None and self.wl is not None:
            qm = self.cur_qm
            if qm is None:
                m = self.cur_mix
                if m <= 1e-7:
                    return self.mg.step(x)
                if m >= 1.0 - 1e-7:
                    return self.wl.step(x)
                ym = self.mg.step(x); yw = self.wl.step(x)
            else:
                w0, w300, w1000, t0 = float(qm[0]), float(qm[1]), float(qm[2]), float(qm[3])
                if w0 <= 1e-7 and w300 <= 1e-7 and w1000 <= 1e-7:
                    return self.mg.step(x)
                if w0 >= 1.0 - 1e-7 and w300 >= 1.0 - 1e-7 and w1000 >= 1.0 - 1e-7:
                    return self.wl.step(x)
                ym = self.mg.step(x); yw = self.wl.step(x)
                age = float(self.wl.fe_s[563])
                if age <= t0:
                    m = w0
                elif age < 300.0:
                    m = w0 + (w300 - w0) * ((age - t0) / max(300.0 - t0, 1.0))
                elif age < 1000.0:
                    m = w300 + (w1000 - w300) * ((age - 300.0) / 700.0)
                else:
                    m = w1000
            self.out[0] = (1.0 - m) * ym[0] + m * yw[0]
            self.out[1] = (1.0 - m) * ym[1] + m * yw[1]
            return self.out
        if self.wl is not None:
            return self.wl.step(x)
        return self.mg.step(x)


def _init_lib(l):
    l.mg_step.restype = None
    if hasattr(l, "mg_spread"): l.mg_spread.restype = C.c_int
    l.wlob8_step.restype = None


def _selftest_reg(e, tag):
    if tag == "b":
        return 3
    if tag == "a0":
        return 0
    if e.qmix is not None:
        for r in (1, 2, 0):
            if 1e-7 < float(e.qmix[r, 0]) < 1.0 - 1e-7:
                return r
        for r in (0, 1, 2):
            if float(e.qmix[r, :3].max()) > 1e-7:
                return r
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


def _selftest(lib, z, tol=5e-3):
    try:
        for tag in _active_tags(z):
            e = _SideEng(lib, z, tag)
            e.set_reg(_selftest_reg(e, tag))
            e.reset()
            out = np.stack([e.step(x).copy() for x in z["ref_x"]])
            if not (np.isfinite(out).all() and np.abs(out - z["ref_" + tag]).max() < tol):
                return False
        return True
    except Exception:
        return False


class PredictionModel:
    def __init__(self):
        z = np.load(HERE / "weights.npz"); self._tmp = tempfile.mkdtemp(prefix="wlob8_"); lib = None
        for so in [HERE / "mgu16x_avx2.so"]:
            try:
                l = C.CDLL(str(so)); _init_lib(l)
                if _selftest(l, z):
                    lib = l; break
                if hasattr(l, "mg_q8_reset"): l.mg_q8_reset()
                if hasattr(l, "wlob8_q8_reset"): l.wlob8_q8_reset()
            except Exception:
                pass
        if lib is None:
            so = Path(self._tmp) / "mgu16x.so"
            subprocess.run(["gcc", "-O3", "-mavx2", "-mfma", "-mf16c", "-ffast-math", "-shared", "-fPIC", "-o", str(so), str(HERE / "mgu16x.c"), str(HERE / "wlob8_c.c"), "-lm"], capture_output=True, timeout=180)
            l = C.CDLL(str(so)); _init_lib(l)
            if not _selftest(l, z, 3e-2):
                raise RuntimeError("C kernel self-test failed")
            lib = l
        if hasattr(lib, "mg_q8_reset"): lib.mg_q8_reset()
        if hasattr(lib, "wlob8_q8_reset"): lib.wlob8_q8_reset()
        shared_wl = _WLOB8Eng(lib, z, "w") if ("w_wdims" in z) else None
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
            for xb in self.buf[:-1]:
                self.eng.step_warm(xb)
            y = self.eng.step(self.buf[-1])
            self.buf = []
            return y.copy() if data_point.need_prediction else None
        y = self.eng.step(x)
        return y.copy() if data_point.need_prediction else None
'''


def _parse_override_arr(val_str):
    vals = [v.strip() for v in val_str.split(',')]
    assert len(vals) == 4, f'Expected 4 comma values, got: {val_str}'
    return tuple(None if v in ('', '-', 'none', 'None') else float(v) for v in vals)


def parse_wlob8_specs(specs, is_b):
    """Parse specs of form ck.pt:wstr[@w15=a,b,c,d][@temp=t0,t1,t2,t3]."""
    pks = []
    v8_ds_ref = None
    leg_ds_ref = None
    um_var_ref = 3
    for sp in specs:
        parts = sp.split('@')
        base_sp = parts[0]
        w15_ov = None
        temp_ov = None
        for mod in parts[1:]:
            k, v = mod.split('=', 1)
            if k == 'w15':
                w15_ov = _parse_override_arr(v)
            elif k == 'temp':
                temp_ov = _parse_override_arr(v)
            else:
                raise ValueError(f'Unknown modifier {k} in spec: {sp}')

        ck_path, wstr = base_sp.split(':', 1)
        ws = [float(v) for v in wstr.split(',')]
        if is_b:
            mw = (0.0, 0.0, 0.0, ws[0])
        elif len(ws) == 1:
            mw = (ws[0], ws[0], ws[0], 0.0)
        elif len(ws) == 3:
            mw = (ws[0], ws[1], ws[2], 0.0)
        else:
            mw = tuple(ws[:4])

        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        cfg = dict(ck['cfg'])
        if 'arch' not in cfg:
            cfg['arch'] = 'wlob2'
        ds = np.asarray(ck['dscale'], dtype=np.float32)
        um_var_ref = int(cfg.get('um_var', 3))
        fe_v = int(cfg.get('fe_ver', cfg.get('ver', 8 if cfg.get('arch') == 'wlob8' else 0)))
        is_v8 = (fe_v == 8) or (ds.shape == (4, 112))
        if is_v8:
            if v8_ds_ref is None:
                v8_ds_ref = ds
        else:
            if leg_ds_ref is None:
                leg_ds_ref = ds

        pks.append(
            pack_wlob8_any_model(
                ck['sd'],
                cfg,
                mw_by_reg=mw,
                fp16_spatial=0,
                w15_override=w15_ov,
                temp_by_reg=temp_ov,
            )
        )
    return merge_dscale5(v8_ds_ref, leg_ds_ref), um_var_ref, pks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('outdir')
    ap.add_argument('zip_path')
    ap.add_argument('--base_zip', default='/workspace/submission_RT91ab_teachAB_F2_int8.zip')
    ap.add_argument('--A_mg', nargs='*', default=[], help='Optional Side-A MinGRU specs ck.pt:w0,w1,w2')
    ap.add_argument('--B_mg_swap', nargs='*', default=[], help='Optional Side-B MinGRU swaps IDX:ck.pt')
    ap.add_argument('--W', nargs='*', default=[], help='Shared WorldLOB8/5/4/3/2 pool specs ck.pt:w0,w1,w2,w3[@...]')
    ap.add_argument('--WA0', nargs='*', default=[])
    ap.add_argument('--WA', nargs='*', default=[])
    ap.add_argument('--WB', nargs='*', default=[])
    ap.add_argument('--mix_a0', default='0.0')
    ap.add_argument('--mix_a', default='0.0')
    ap.add_argument('--mix_b', default='0.0')
    ap.add_argument('--qmix_a0', default='')
    ap.add_argument('--qmix_a', default='', help='Optional causal quote-age ramp for A: r0_w0,w300,w1000,t0;...')
    ap.add_argument('--qmix_b', default='', help='Optional causal quote-age ramp for B')
    ap.add_argument('--mg_b_keep', default='all')
    ap.add_argument('--keep_base_a0', type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    with zipfile.ZipFile(args.base_zip) as zf:
        z = dict(np.load(io.BytesIO(zf.read('weights.npz'))))
        mg_c = zf.read('mgu16x.c').decode()
        if 'mg_q8_dot_vnni' not in mg_c:
            mg_c = _upgrade_mgu16x_vnni(mg_c)

    for k in [k for k in list(z.keys()) if k.startswith(('wlob3_', 'wlob4_', 'wlob5_', 'wlob8_'))]:
        z.pop(k, None)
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

    wlob8_c = open('/workspace/cx/agy_exp/wlob8_c.c').read()
    open(os.path.join(args.outdir, 'mgu16x.c'), 'w').write(mg_c)
    open(os.path.join(args.outdir, 'wlob8_c.c'), 'w').write(wlob8_c)
    open(os.path.join(args.outdir, 'solution.py'), 'w').write(SOLUTION_PY)

    so_path = os.path.join(args.outdir, 'mgu16x_avx2.so')
    subprocess.run(
        ['gcc', '-O3', '-mavx2', '-mfma', '-mf16c', '-ffast-math', '-shared', '-fPIC', '-o', so_path,
         os.path.join(args.outdir, 'mgu16x.c'), os.path.join(args.outdir, 'wlob8_c.c'), '-lm'],
        check=True,
    )

    ft_d, ft_pnl = build_fe8_tables()
    z['wlob8_ft_d'] = ft_d
    z['wlob8_ft_pnl'] = ft_pnl
    if os.path.exists('/workspace/submission_RT97_exactrouter_int8.zip'):
        with zipfile.ZipFile('/workspace/submission_RT97_exactrouter_int8.zip') as zrt:
            z97 = np.load(io.BytesIO(zrt.read('weights.npz')))
            z['rt_wq'] = z97['rt_wq']
            z['rt_VA'] = z97['rt_VA']
    else:
        qv4 = torch.load('/workspace/cx/runs/qtd_v4_sym.pt', map_location='cpu', weights_only=False)
        q0 = torch.load('/workspace/cx/runs/qtd.pt', map_location='cpu', weights_only=False)
        sl4 = torch.exp(qv4['L'].double())
        z['rt_wq'] = (
            torch.cat([torch.zeros(4, 1, dtype=torch.float64), torch.cumsum(sl4, 1)], 1).numpy()
            + np.asarray(qv4['c0'], dtype=np.float64)[:, None]
        )
        z['rt_VA'] = q0['A'].double().numpy()

    qmix_map = {'a0': _parse_qmix(args.qmix_a0), 'a': _parse_qmix(args.qmix_a), 'b': _parse_qmix(args.qmix_b)}
    for t_k, qm in qmix_map.items():
        if qm is not None:
            z[f'{t_k}_qmix'] = qm
        else:
            z.pop(f'{t_k}_qmix', None)

    if args.W:
        ds, umv, pks = parse_wlob8_specs(args.W, False)
        z['w_wumvar'] = np.int32(umv)
        z['w_wdscale'] = ds
        z['w_wdims'] = np.stack([p[0] for p in pks]).astype(np.int32)
        for i, (_, wf, wh) in enumerate(pks):
            z[f'w_wf{i}'] = wf
            z[f'w_wh{i}'] = wh
        for tag, mix_s, is_b in [('a0', args.mix_a0, False), ('a', args.mix_a, False), ('b', args.mix_b, True)]:
            if tag == 'a0' and not args.keep_base_a0 and qmix_map['a0'] is None and float(str(mix_s).split(',')[0]) <= 1e-7:
                continue
            mix_arr = _parse_mix(mix_s, is_b)
            z[f'{tag}_mix'] = mix_arr
            regs_used = [3] if is_b else ([0] if tag == 'a0' else [0, 1, 2])
            qm = qmix_map[tag]
            pure_wl = (
                all(float(qm[r, :3].min()) >= 1.0 - 1e-7 for r in regs_used)
                if qm is not None
                else all(mix_arr[r] >= 1.0 - 1e-7 for r in regs_used)
            )
            if pure_wl:
                for k in [k for k in list(z.keys()) if k.startswith(f'{tag}_') and not k.startswith((f'{tag}_w', f'{tag}_mix', f'{tag}_qmix'))]:
                    z.pop(k, None)

    for tag, specs, mix_s, is_b in [
        ('a0', args.WA0, args.mix_a0, False),
        ('a', args.WA, args.mix_a, False),
        ('b', args.WB, args.mix_b, True),
    ]:
        if specs:
            mix_arr = _parse_mix(mix_s, is_b)
            ds, umv, pks = parse_wlob8_specs(specs, is_b)
            z[f'{tag}_mix'] = mix_arr
            z[f'{tag}_wumvar'] = np.int32(umv)
            z[f'{tag}_wdscale'] = ds
            z[f'{tag}_wdims'] = np.stack([p[0] for p in pks]).astype(np.int32)
            for i, (_, wf, wh) in enumerate(pks):
                z[f'{tag}_wf{i}'] = wf
                z[f'{tag}_wh{i}'] = wh
            regs_used = [3] if is_b else ([0] if tag == 'a0' else [0, 1, 2])
            qm = qmix_map[tag]
            pure_wl = (
                all(float(qm[r, :3].min()) >= 1.0 - 1e-7 for r in regs_used)
                if qm is not None
                else all(mix_arr[r] >= 1.0 - 1e-7 for r in regs_used)
            )
            if pure_wl:
                for k in [k for k in list(z.keys()) if k.startswith(f'{tag}_') and not k.startswith((f'{tag}_w', f'{tag}_mix', f'{tag}_qmix'))]:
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
        if hasattr(lib, 'wlob8_q8_reset'): lib.wlob8_q8_reset()

    np.savez_compressed(os.path.join(args.outdir, 'weights.npz'), **z)
    ok = sol._selftest(lib, dict(np.load(os.path.join(args.outdir, 'weights.npz'))))
    assert ok, 'Self-test failed!'

    os.makedirs(os.path.dirname(os.path.abspath(args.zip_path)), exist_ok=True)
    with zipfile.ZipFile(args.zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zout:
        for fn in ('solution.py', 'weights.npz', 'mgu16x.c', 'wlob8_c.c', 'mgu16x_avx2.so'):
            zout.write(os.path.join(args.outdir, fn), arcname=fn)
    mb_sz = os.path.getsize(args.zip_path) / (1024 * 1024)
    print(f'BUILT {args.zip_path} ({mb_sz:.2f} MB) tags={tags} selftest={ok}')
    assert mb_sz < 20.0, f'Zip exceeds 20 MB limit: {mb_sz:.2f} MB'


if __name__ == '__main__':
    main()
