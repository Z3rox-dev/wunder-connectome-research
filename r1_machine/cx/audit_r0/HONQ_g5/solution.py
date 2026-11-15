"""Alfa Connectome submission: regime-routed WorldLOB5/v4/v3/v2 + mgu16x AVX-512 VNNI / AVX2 C inference."""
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


class _WLOB5Eng:
    def __init__(self, lib, z, tag):
        P = C.POINTER(C.c_float); PH = C.POINTER(C.c_uint16)
        dims = z[tag + "_wdims"].astype(np.int32); self.nm = len(dims)
        self.um_var = int(z[tag + "_wumvar"]) if (tag + "_wumvar") in z else 3
        self.hdr = np.ascontiguousarray(dims.ravel())
        self.dscale = np.ascontiguousarray(z[tag + "_wdscale"], np.float32)
        self.ft_d = np.ascontiguousarray(z["wlob5_ft_d"], np.float64)
        self.ft_pnl = np.ascontiguousarray(z["wlob5_ft_pnl"], np.float32)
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
        self.f = lib.wlob5_step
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
                self.wl = _WLOB5Eng(lib, z, tag)
            elif shared_wl is not None:
                self.wl = shared_wl
            else:
                self.wl = _WLOB5Eng(lib, z, "w")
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
    l.wlob5_step.restype = None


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
        z = np.load(HERE / "weights.npz"); self._tmp = tempfile.mkdtemp(prefix="wlob5_"); lib = None
        for so in [HERE / "mgu16x_avx2.so"]:
            try:
                l = C.CDLL(str(so)); _init_lib(l)
                if _selftest(l, z):
                    lib = l; break
                if hasattr(l, "mg_q8_reset"): l.mg_q8_reset()
                if hasattr(l, "wlob5_q8_reset"): l.wlob5_q8_reset()
            except Exception:
                pass
        if lib is None:
            so = Path(self._tmp) / "mgu16x.so"
            subprocess.run(["gcc", "-O3", "-mavx2", "-mfma", "-mf16c", "-ffast-math", "-shared", "-fPIC", "-o", str(so), str(HERE / "mgu16x.c"), str(HERE / "wlob5_c.c"), "-lm"], capture_output=True, timeout=180)
            l = C.CDLL(str(so)); _init_lib(l)
            if not _selftest(l, z, 3e-2):      # fb 11-13: a build by another gcc differs from the shipped reference by up to 0.01 (gcc 10-14 measured)
                raise RuntimeError("C kernel self-test failed")
            lib = l
        if hasattr(lib, "mg_q8_reset"): lib.mg_q8_reset()
        if hasattr(lib, "wlob5_q8_reset"): lib.wlob5_q8_reset()
        shared_wl = _WLOB5Eng(lib, z, "w") if ("w_wdims" in z) else None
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
