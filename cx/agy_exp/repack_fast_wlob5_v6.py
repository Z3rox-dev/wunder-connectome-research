#!/usr/bin/env python3
"""Repack a wlob5+mgu16x submission zip with mgu16x_fast.c + wlob5_fast.c + optimized solution.py.

Verifies:
1. Original vs fast kernel prediction parity across active tags and regimes (r0..r3)
2. step_batch vs step-by-step exact equivalence (< 1e-7)
3. Updated _selftest under native VNNI, forced AVX2 (WLOB_NO_VNNI=1), and gcc fallback
"""
import argparse
import ctypes as C
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
import numpy as np

SOLUTION_PY = '''"""Alfa Connectome submission: accelerated AVX-512 VNNI / AVX2 WorldLOB5 + mgu16x C inference."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import ctypes as C, subprocess, tempfile
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
NF = 112
WARM = 99
_F32 = np.dtype(np.float32)
_F64 = np.dtype(np.float64)
_ERFC = None

PF = C.POINTER(C.c_float)
PH = C.POINTER(C.c_uint16)
PD = C.POINTER(C.c_double)
PI = C.POINTER(C.c_int32)
PPF = C.POINTER(PF)
PPH = C.POINTER(PH)
_NULL_F = PF()
_NULL_D = PD()
_NULL_I = PI()
_NULL_PF = PPF()
_NULL_PH = PPH()


def _u16_bits(arr):
    a = np.ascontiguousarray(arr)
    return a.view(np.uint16) if a.dtype == np.float16 else a.astype(np.uint16, copy=False)


def _load_wh(z, k):
    if (k + "_q8") in z:
        q = z[k + "_q8"].reshape(-1, 64).astype(np.float32)
        s = z[k + "_sc"].astype(np.float32)[:, None]
        n = int(z[k + "_n"])
        return (q * s).ravel()[:n].astype(np.float16).view(np.uint16)
    return _u16_bits(z[k])


def _sbuf(h):
    d, H, L, nb, U, E, S, SS, HI, SX = [int(v) for v in h]
    return NF + 1 + 44 + L * H + 2 * SX * NF + 7 * d + 2 * NF + 176 + 6 * max(d, H) + 2 * nb + max(2 * E + 16, 4 * SS + 48, 6 * SS + 16 + 2 * HI + 32) + (8 * d + 400) + 2 * SX * NF + 64


class _MGEng:
    def __init__(self, lib, z, tag):
        dims = z[tag + "_dims"].astype(np.int32)
        self.nm = len(dims)
        self.hdr = np.ascontiguousarray(dims.ravel(), dtype=np.int32)
        self.S = [np.zeros(_sbuf(h), np.float32) for h in dims]
        self.Sp = (PF * self.nm)(*[s.ctypes.data_as(PF) for s in self.S])
        self.hp = self.hdr.ctypes.data_as(PI)
        self.Wf = [np.ascontiguousarray(z["%s_f%d" % (tag, i)], dtype=np.float32).copy() for i in range(self.nm)]
        self.Wh = [_u16_bits(z["%s_h%d" % (tag, i)]) for i in range(self.nm)]
        self.Wfp = (PF * self.nm)(*[w.ctypes.data_as(PF) for w in self.Wf])
        self.Whp = (PH * self.nm)(*[w.ctypes.data_as(PH) for w in self.Wh])
        self.m10 = [(i, np.ascontiguousarray(z["%s_m10_%d" % (tag, i)], np.float32)) for i in range(self.nm) if ("%s_m10_%d" % (tag, i)) in z]
        self.m10s = [(i, np.ascontiguousarray(z["%s_m10s_%d" % (tag, i)], np.float32)) for i in range(self.nm) if ("%s_m10s_%d" % (tag, i)) in z]
        self.sw = np.ascontiguousarray(z["sw"], np.float32) if "sw" in z else None
        self.nm10s = len(self.m10s)
        n_m = max(1, self.nm10s)
        self.m10s_tail = (C.c_int32 * n_m)(*([ms.shape[2] for _, ms in self.m10s] if self.nm10s else [0]))
        self.m10s_dst = (PF * n_m)(*(
            [C.cast(self.Wf[i].ctypes.data + (self.Wf[i].size - ms.shape[2]) * 4, PF) for i, ms in self.m10s]
            if self.nm10s else [_NULL_F]
        ))
        self._m10s_keep = [[np.ascontiguousarray(ms[r], np.float32) for _, ms in self.m10s] for r in range(4)]
        self._m10s_src_reg = [
            (PF * n_m)(*([arr.ctypes.data_as(PF) for arr in self._m10s_keep[r]] if self.nm10s else [_NULL_F]))
            for r in range(4)
        ]
        self.has_c_sw = bool(self.sw is not None and self.nm10s > 0 and self.m10s[0][1].shape[1] == 4)
        self._sw_rows = [
            self.sw[r].ctypes.data_as(PF) if (self.has_c_sw and r in (0, 2)) else _NULL_F
            for r in range(4)
        ]
        self.qtd = []
        if (tag + "_qtd") in z:
            for i in z[tag + "_qtd"]:
                ii = int(i)
                off = 112 + int(dims[ii][9])
                kcs = "%s_qcs_%d" % (tag, ii)
                kms = "%s_qms_%d" % (tag, ii)
                qcs = np.ascontiguousarray(z[kcs if kcs in z else "qtd_cs"], np.float32)
                qms = np.ascontiguousarray(z[kms if kms in z else "qtd_ms"], np.float32)
                self.qtd.append((ii, off, qcs, qms))
        self.pq = [np.ascontiguousarray(z["qpx_q"][r], np.float64) for r in range(4)] if "qpx_q" in z else None
        self.pqp = [q.ctypes.data_as(PD) for q in self.pq] if self.pq is not None else None
        self.pa = np.ascontiguousarray(z["qpx_a1"], np.float64) if "qpx_a1" in z else None
        self.pap = self.pa.ctypes.data_as(PD) if self.pa is not None else None
        self.f_sp = getattr(lib, "mg_spread", None)
        self.f = lib.mg_step
        self.f_ex = getattr(lib, "mg_step_ex", None)
        self.last_st_c = C.c_int32(-1)
        self.reg = 3 if tag == "b" else 0
        self.last_st = -1
        self.out = np.zeros(2, np.float32)
        self.op = self.out.ctypes.data_as(PF)
        self.xb = np.zeros(NF, np.float32)
        self.xp = self.xb.ctypes.data_as(PF)
        self.cur_sw_r = self._sw_rows[self.reg]
        self.cur_m10s_src = self._m10s_src_reg[self.reg]
        self.set_reg(self.reg)
        self.reset()

    def set_reg(self, r):
        ri = int(r)
        self.reg = ri
        self.last_st = -1
        self.last_st_c.value = -1
        for i, o, qcs, qms in self.qtd:
            w = self.Wf[i]
            for b in range(4):
                p = o + b * 357 + 4
                w[p:p + 199] = qcs[ri]
                w[p + 320:p + 353] = qms[ri, b]
        for i, m in self.m10:
            self.Wf[i][-m.shape[1]:] = m[ri]
        for i, ms in self.m10s:
            self.Wf[i][-ms.shape[2]:] = ms[ri, 0]
        self.cur_sw_r = self._sw_rows[ri]
        self.cur_m10s_src = self._m10s_src_reg[ri]

    def reset(self):
        self.last_st = -1
        self.last_st_c.value = -1
        for s in self.S:
            s[:] = 0.0
            s[NF] = 1.0

    def _xptr(self, x):
        self.xb[:] = x
        return self.xp

    def step(self, x, need_out=1):
        xp = self._xptr(x)
        if self.m10s:
            if self.m10s[0][1].shape[1] == 12 and self.pqp is not None and self.f_sp is not None:
                st = self.f_sp(self.xp, self.pqp[self.reg], self.pap)
                if st != self.last_st_c.value:
                    self.last_st = st
                    self.last_st_c.value = st
                    r = self.reg
                    for i, ms in self.m10s:
                        self.Wf[i][-ms.shape[2]:] = ms[r, st]
            elif self.sw is not None and (self.reg == 0 or self.reg == 2):
                w = self.sw[self.reg]
                st = int(np.rint(np.dot(self.xb[:22], w[:22]) + w[22])) - 1
                st = 0 if st < 0 else (3 if st > 3 else st)
                if st != self.last_st_c.value:
                    self.last_st = st
                    self.last_st_c.value = st
                    r = self.reg
                    for i, ms in self.m10s:
                        self.Wf[i][-ms.shape[2]:] = ms[r, st]
        if self.f_ex is not None:
            self.f_ex(self.nm, self.hp, self.Wfp, self.Whp, self.Sp, xp, self.op, int(need_out))
        else:
            self.f(self.nm, self.hp, self.Wfp, self.Whp, self.Sp, xp, self.op)
        return self.out


class _WLOB5Eng:
    def __init__(self, lib, z, tag):
        dims = z[tag + "_wdims"].astype(np.int32)
        self.nm = len(dims)
        self.um_var = int(z[tag + "_wumvar"]) if (tag + "_wumvar") in z else 3
        self.hdr = np.ascontiguousarray(dims.ravel(), dtype=np.int32)
        self.dscale = np.ascontiguousarray(z[tag + "_wdscale"], np.float32)
        self.ft_d = np.ascontiguousarray(z["wlob5_ft_d"], np.float64)
        self.ft_pnl = np.ascontiguousarray(z["wlob5_ft_pnl"], np.float32)
        self.fe_s = np.zeros(1024, np.float64)
        self.Wf = [np.ascontiguousarray(z["%s_wf%d" % (tag, i)], np.float32) for i in range(self.nm)]
        self.Wh = [_load_wh(z, "%s_wh%d" % (tag, i)) for i in range(self.nm)]
        self.S = []
        for h in dims:
            d, H_st, L, K = int(h[0]), int(h[1]), int(h[2]), int(h[3])
            self.S.append(np.zeros(max(16, L * H_st + (L * (K - 1) * d if K > 1 else 0)), np.float32))
        self.Wfp = (PF * self.nm)(*[w.ctypes.data_as(PF) for w in self.Wf])
        self.Whp = (PH * self.nm)(*[w.ctypes.data_as(PH) for w in self.Wh])
        self.Sp = (PF * self.nm)(*[s.ctypes.data_as(PF) for s in self.S])
        self.xb = np.zeros(NF, np.float32)
        self.out = np.zeros(2, np.float32)
        self.dsp = self.dscale.ctypes.data_as(PF)
        self.ftdp = self.ft_d.ctypes.data_as(PD)
        self.ftpnlp = self.ft_pnl.ctypes.data_as(PF)
        self.fesp = self.fe_s.ctypes.data_as(PD)
        self.hp = self.hdr.ctypes.data_as(PI)
        self.xp = self.xb.ctypes.data_as(PF)
        self.op = self.out.ctypes.data_as(PF)
        self.f = lib.wlob5_step
        self.f_ex = getattr(lib, "wlob5_step_ex", None)
        self.reg = 3 if tag == "b" else 0
        self.reset()

    def set_reg(self, r):
        self.reg = int(r)

    def reset(self):
        self.fe_s.fill(0.0)
        self.fe_s[0] = 1.0
        for s in self.S:
            s.fill(0.0)

    def _xptr(self, x):
        self.xb[:] = x
        return self.xp

    def step(self, x, need_out=1, skip_head_age=0.0):
        xp = self._xptr(x)
        if self.f_ex is not None:
            self.f_ex(self.nm, self.reg, self.um_var, self.dsp, self.ftdp, self.ftpnlp, self.fesp, self.hp, self.Wfp, self.Whp, self.Sp, xp, self.op, int(need_out), float(skip_head_age))
        else:
            self.f(self.nm, self.reg, self.um_var, self.dsp, self.ftdp, self.ftpnlp, self.fesp, self.hp, self.Wfp, self.Whp, self.Sp, xp, self.op)
        return self.out


class _SideEng:
    def __init__(self, lib, z, tag, shared_wl=None):
        if (tag + "_mix") in z:
            ma = np.asarray(z[tag + "_mix"], dtype=np.float32).ravel()
            self.mix_arr = ma if ma.size == 4 else np.full(4, float(ma[0]), dtype=np.float32)
        else:
            self.mix_arr = np.zeros(4, dtype=np.float32)
        self.qmix = np.ascontiguousarray(z[tag + "_qmix"], dtype=np.float32) if (tag + "_qmix") in z else None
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
        self._outp = self.out.ctypes.data_as(PF)
        self._qmix_fn = getattr(lib, "wlob5_qmix_step", None)
        self._batch_fn = getattr(lib, "wlob5_side_batch", None)
        self._qm_rows = [
            np.ascontiguousarray(self.qmix[r], np.float32) if self.qmix is not None
            else np.array([float(self.mix_arr[r]), float(self.mix_arr[r]), float(self.mix_arr[r]), 0.0], dtype=np.float32)
            for r in range(4)
        ]
        self._qm_ptrs = [q.ctypes.data_as(PF) for q in self._qm_rows]
        self._can_c_mg = (self.mg is None) or not (self.mg.m10s and self.mg.m10s[0][1].shape[1] == 12 and self.mg.pqp is not None and self.mg.f_sp is not None)
        self._use_c_qmix = (self._qmix_fn is not None) and self._can_c_mg
        self._use_c_batch = (self._batch_fn is not None) and self._can_c_mg
        self.xb = np.zeros(NF, np.float32)
        self.xp = self.xb.ctypes.data_as(PF)
        r_init = 3 if tag == "b" else 0
        self.reg = r_init
        self.mode = 0
        self.cur_mix = float(self.mix_arr[r_init])
        self.cur_qm = self.qmix[r_init] if self.qmix is not None else None
        self._cur_qm_p = self._qm_ptrs[r_init]
        self._ctx = None
        self._use_ctx = False
        self._c_step = None
        self._c_step_f64 = None
        self._c_step_f32 = None
        self._c_batch = None
        self._c_set_reg = None
        self._c_free = None
        self.set_reg(r_init)
        if self._can_c_mg and hasattr(lib, "wlob5_ctx_new"):
            self._ctx = lib.wlob5_ctx_new(
                self.mode, *self._c_wl_args(), *self._c_mg_args(),
                self._cur_qm_p, self.xp, self._outp,
            )
            if self._ctx:
                self._c_step = lib.wlob5_ctx_step
                self._c_step_f64 = getattr(lib, "wlob5_ctx_step_f64", None)
                self._c_step_f32 = getattr(lib, "wlob5_ctx_step_f32", None)
                self._c_batch = lib.wlob5_ctx_batch
                self._c_set_reg = lib.wlob5_ctx_set_reg
                self._c_free = lib.wlob5_ctx_free
                self._use_ctx = True

    def __del__(self):
        ctx = getattr(self, "_ctx", None)
        free_fn = getattr(self, "_c_free", None)
        if ctx and free_fn is not None:
            try:
                free_fn(ctx)
            except Exception:
                pass
            self._ctx = None

    def _c_wl_args(self):
        wl = self.wl
        if wl is not None:
            return (wl.nm, self.reg, wl.um_var, wl.dsp, wl.ftdp, wl.ftpnlp, wl.fesp, wl.hp, wl.Wfp, wl.Whp, wl.Sp)
        return (0, self.reg, 3, _NULL_F, _NULL_D, _NULL_F, _NULL_D, _NULL_I, _NULL_PF, _NULL_PH, _NULL_PF)

    def _c_mg_args(self):
        mg = self.mg
        if mg is not None:
            return (mg.nm, mg.hp, mg.Wfp, mg.Whp, mg.Sp, mg.cur_sw_r, mg.nm10s, mg.m10s_dst, mg.cur_m10s_src, mg.m10s_tail, C.byref(mg.last_st_c))
        return (0, _NULL_I, _NULL_PF, _NULL_PH, _NULL_PF, _NULL_F, 0, _NULL_PF, _NULL_PF, _NULL_I, _NULL_I)

    def set_reg(self, r):
        ri = int(r)
        self.reg = ri
        self.cur_mix = float(self.mix_arr[ri])
        self.cur_qm = self.qmix[ri] if self.qmix is not None else None
        self._cur_qm_p = self._qm_ptrs[ri]
        if self.mg is not None:
            self.mg.set_reg(ri)
        if self.wl is not None:
            self.wl.set_reg(ri)
        if self.mg is not None and self.wl is not None:
            qm = self._qm_rows[ri]
            if float(qm[:3].max()) <= 1e-7:
                self.mode = 0
            elif float(qm[:3].min()) >= 1.0 - 1e-7:
                self.mode = 1
            else:
                self.mode = 2
        elif self.wl is not None:
            self.mode = 1
        else:
            self.mode = 0
        if self._use_ctx:
            sw_r = self.mg.cur_sw_r if self.mg is not None else _NULL_F
            src = self.mg.cur_m10s_src if self.mg is not None else _NULL_PF
            self._c_set_reg(self._ctx, self.mode, ri, sw_r, src, self._cur_qm_p)

    def reset(self):
        if self.mg is not None:
            self.mg.reset()
        if self.wl is not None:
            self.wl.reset()

    def _xptr(self, x):
        self.xb[:] = x
        return self.xp

    def step(self, x):
        if self._use_ctx:
            self.xb[:] = x
            self._c_step(self._ctx, 1)
            return self.out
        if self.mode == 2:
            if self._use_c_qmix:
                xp = self._xptr(x)
                wl = self.wl
                mg = self.mg
                self._qmix_fn(
                    wl.nm, self.reg, wl.um_var, wl.dsp, wl.ftdp, wl.ftpnlp, wl.fesp,
                    wl.hp, wl.Wfp, wl.Whp, wl.Sp,
                    mg.nm, mg.hp, mg.Wfp, mg.Whp, mg.Sp,
                    mg.cur_sw_r, mg.nm10s, mg.m10s_dst, mg.cur_m10s_src, mg.m10s_tail,
                    C.byref(mg.last_st_c), self._cur_qm_p, xp, self._outp,
                )
                return self.out
            qm = self.cur_qm
            if qm is None:
                m = self.cur_mix
                ym = self.mg.step(x)
                yw = self.wl.step(x)
            else:
                w0, w300, w1000, t0 = float(qm[0]), float(qm[1]), float(qm[2]), float(qm[3])
                ym = self.mg.step(x)
                yw = self.wl.step(x)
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
        if self.mode == 1:
            return self.wl.step(x)
        if self._use_c_batch and self.mg.has_c_sw and self.reg in (0, 2):
            xp = self._xptr(x)
            self._batch_fn(0, 1, 1, *self._c_wl_args(), *self._c_mg_args(), self._cur_qm_p, xp, self._outp)
            return self.out
        return self.mg.step(x)

    def step_noop(self, x):
        if self._use_ctx:
            self.xb[:] = x
            self._c_step(self._ctx, 0)
            return
        if self._use_c_batch:
            xp = self._xptr(x)
            self._batch_fn(self.mode, 1, 0, *self._c_wl_args(), *self._c_mg_args(), self._cur_qm_p, xp, self._outp)
            return
        self.step(x)

    def step_batch(self, X, last_need_out=1):
        T = int(len(X))
        if T <= 0:
            return None
        if self._use_ctx:
            Xa = X if (type(X) is np.ndarray and X.dtype == _F32 and X.flags.c_contiguous) else np.ascontiguousarray(X, dtype=np.float32)
            self._c_batch(self._ctx, Xa.ctypes.data_as(PF), T, int(bool(last_need_out)))
            return self.out if last_need_out else None
        if self._use_c_batch:
            Xa = np.ascontiguousarray(X, dtype=np.float32)
            self._batch_fn(self.mode, T, int(bool(last_need_out)), *self._c_wl_args(), *self._c_mg_args(), self._cur_qm_p, Xa.ctypes.data_as(PF), self._outp)
            return self.out if last_need_out else None
        y = None
        for xb in X:
            y = self.step(xb)
        return y if last_need_out else None


def _init_lib(l):
    l.mg_step.restype = None
    l.mg_step.argtypes = [C.c_int, PI, PPF, PPH, PPF, PF, PF]
    if hasattr(l, "mg_step_ex"):
        l.mg_step_ex.restype = None
        l.mg_step_ex.argtypes = [C.c_int, PI, PPF, PPH, PPF, PF, PF, C.c_int]
    if hasattr(l, "mg_spread"):
        l.mg_spread.restype = C.c_int
    l.wlob5_step.restype = None
    l.wlob5_step.argtypes = [C.c_int, C.c_int, C.c_int, PF, PD, PF, PD, PI, PPF, PPH, PPF, PF, PF]
    if hasattr(l, "wlob5_step_ex"):
        l.wlob5_step_ex.restype = None
        l.wlob5_step_ex.argtypes = [C.c_int, C.c_int, C.c_int, PF, PD, PF, PD, PI, PPF, PPH, PPF, PF, PF, C.c_int, C.c_float]
    if hasattr(l, "wlob5_qmix_step"):
        l.wlob5_qmix_step.restype = None
        l.wlob5_qmix_step.argtypes = [
            C.c_int, C.c_int, C.c_int, PF, PD, PF, PD, PI, PPF, PPH, PPF,
            C.c_int, PI, PPF, PPH, PPF, PF, C.c_int, PPF, PPF, PI, PI, PF, PF, PF,
        ]
    if hasattr(l, "wlob5_side_batch"):
        l.wlob5_side_batch.restype = None
        l.wlob5_side_batch.argtypes = [
            C.c_int, C.c_int, C.c_int,
            C.c_int, C.c_int, C.c_int, PF, PD, PF, PD, PI, PPF, PPH, PPF,
            C.c_int, PI, PPF, PPH, PPF, PF, C.c_int, PPF, PPF, PI, PI, PF, PF, PF,
        ]
    if hasattr(l, "wlob5_ctx_new"):
        l.wlob5_ctx_new.restype = C.c_void_p
        l.wlob5_ctx_new.argtypes = [
            C.c_int,
            C.c_int, C.c_int, C.c_int, PF, PD, PF, PD, PI, PPF, PPH, PPF,
            C.c_int, PI, PPF, PPH, PPF, PF, C.c_int, PPF, PPF, PI, PI, PF, PF, PF,
        ]
    if hasattr(l, "wlob5_ctx_set_reg"):
        l.wlob5_ctx_set_reg.restype = None
        l.wlob5_ctx_set_reg.argtypes = [C.c_void_p, C.c_int, C.c_int, PF, PPF, PF]
    if hasattr(l, "wlob5_ctx_step"):
        l.wlob5_ctx_step.restype = None
        l.wlob5_ctx_step.argtypes = [C.c_void_p, C.c_int]
    if hasattr(l, "wlob5_ctx_step_f64"):
        l.wlob5_ctx_step_f64.restype = None
        l.wlob5_ctx_step_f64.argtypes = [C.c_void_p, C.c_void_p, C.c_int]
    if hasattr(l, "wlob5_ctx_step_f32"):
        l.wlob5_ctx_step_f32.restype = None
        l.wlob5_ctx_step_f32.argtypes = [C.c_void_p, C.c_void_p, C.c_int]
    if hasattr(l, "wlob5_ctx_batch"):
        l.wlob5_ctx_batch.restype = None
        l.wlob5_ctx_batch.argtypes = [C.c_void_p, PF, C.c_int, C.c_int]
    if hasattr(l, "wlob5_ctx_free"):
        l.wlob5_ctx_free.restype = None
        l.wlob5_ctx_free.argtypes = [C.c_void_p]
    if hasattr(l, "wlob5_decide_reg"):
        l.wlob5_decide_reg.restype = C.c_int
        l.wlob5_decide_reg.argtypes = [PF, C.c_int, PD, PD, PD, PD, PD, PD]
    if hasattr(l, "mg_has_vnni"):
        l.mg_has_vnni.restype = C.c_int
    if hasattr(l, "wlob5_has_vnni"):
        l.wlob5_has_vnni.restype = C.c_int


def _selftest_reg(e, tag):
    if tag == "b":
        return 3
    if tag == "a0":
        return 0
    for r in (1, 2, 0):
        if e.qmix is not None and 1e-7 < float(e.qmix[r, 0]) < 1.0 - 1e-7:
            return r
    for r in (1, 2, 0):
        if 1e-7 < e.mix_arr[r] < 1.0 - 1e-7:
            return r
    for r in (0, 1, 2):
        if e.mix_arr[r] > 1e-7 or (e.qmix is not None and float(e.qmix[r].max()) > 1e-7):
            return r
    return 0


def _active_tags(z):
    return tuple(
        t for t in ("a0", "a", "b")
        if ((t + "_dims") in z or (t + "_wdims") in z or ((t + "_mix") in z and "w_wdims" in z))
    )


def _selftest(lib, z, tol=5e-3):
    try:
        ref_x = np.ascontiguousarray(z["ref_x"], dtype=np.float32)
        for tag in _active_tags(z):
            e = _SideEng(lib, z, tag)
            e.set_reg(_selftest_reg(e, tag))
            e.reset()
            out = np.stack([e.step(x).copy() for x in ref_x])
            if not (np.isfinite(out).all() and np.abs(out - z["ref_" + tag]).max() < tol):
                return False
            if len(ref_x) >= 2:
                e.reset()
                b = e.step_batch(ref_x, 1)
                if not (np.isfinite(b).all() and np.abs(b - out[-1]).max() < 1e-5):
                    return False
        return True
    except Exception:
        return False


class PredictionModel:
    def __init__(self):
        z = np.load(HERE / "weights.npz")
        self._tmp = tempfile.mkdtemp(prefix="wlob5_")
        lib = None
        for so in [HERE / "mgu16x_avx2.so"]:
            try:
                l = C.CDLL(str(so))
                _init_lib(l)
                if _selftest(l, z):
                    lib = l
                    break
                if hasattr(l, "mg_q8_reset"):
                    l.mg_q8_reset()
                if hasattr(l, "wlob5_q8_reset"):
                    l.wlob5_q8_reset()
            except Exception:
                pass
        if lib is None:
            so = Path(self._tmp) / "mgu16x.so"
            subprocess.run(["gcc", "-O3", "-mavx2", "-mfma", "-mf16c", "-ffast-math", "-shared", "-fPIC", "-o", str(so), str(HERE / "mgu16x.c"), str(HERE / "wlob5_c.c"), "-lm"], capture_output=True, timeout=180)
            l = C.CDLL(str(so))
            _init_lib(l)
            if not _selftest(l, z, 3e-2):      # fb 11-13: a build by another gcc differs from the shipped reference by up to 0.01 (gcc 10-14 measured)
                raise RuntimeError("C kernel self-test failed")
            lib = l
        if hasattr(lib, "mg_q8_reset"):
            lib.mg_q8_reset()
        if hasattr(lib, "wlob5_q8_reset"):
            lib.wlob5_q8_reset()
        shared_wl = _WLOB5Eng(lib, z, "w") if ("w_wdims" in z) else None
        has_a0 = "a0" in _active_tags(z)
        self.A0 = _SideEng(lib, z, "a0", shared_wl=shared_wl) if has_a0 else None
        self.A = _SideEng(lib, z, "a", shared_wl=shared_wl)
        self.B = _SideEng(lib, z, "b", shared_wl=shared_wl)
        self.mu = np.ascontiguousarray(z["clf_mu"], dtype=np.float64)
        self.sd = np.ascontiguousarray(z["clf_sd"], dtype=np.float64)
        self.cw = np.ascontiguousarray(z["clf_coef"], dtype=np.float64)
        self.cb = np.ascontiguousarray(z["clf_b"], dtype=np.float64)
        self.seq = None
        self.rt_wq = np.ascontiguousarray(z["rt_wq"], np.float64) if "rt_wq" in z else None
        self.rt_VA = np.ascontiguousarray(z["rt_VA"], np.float64) if "rt_VA" in z else None
        self._wbuf = np.empty((WARM, NF), dtype=np.float32)
        self._mup = self.mu.ctypes.data_as(PD)
        self._sdp = self.sd.ctypes.data_as(PD)
        self._cwp = self.cw.ctypes.data_as(PD)
        self._cbp = self.cb.ctypes.data_as(PD)
        self._rt_wqp = self.rt_wq.ctypes.data_as(PD) if self.rt_wq is not None else PD()
        self._rt_VAp = self.rt_VA.ctypes.data_as(PD) if self.rt_VA is not None else PD()
        self._wbufp = self._wbuf.ctypes.data_as(PF)
        self._decide_fn = getattr(lib, "wlob5_decide_reg", None)
        self._pr = None
        self._pr_on = False
        self._pr_log = None
        self._pr_mw_log = None
        self._pr_mw = None
        try:
            if "pr_w" in z and self.B is not None and self.B.wl is not None:
                ns = [int(v) for v in np.asarray(z["pr_n"]).ravel()]
                thr = float(np.asarray(z["pr_thr"]).ravel()[0])
                ro_arr = np.asarray(z["pr_ro"], dtype=np.float64)
                nm_b = len(self.B.wl.Wf)
                if ro_arr.ndim == 1:
                    ro_mat = np.broadcast_to(ro_arr.reshape(1, 2), (nm_b, 2)).copy()
                else:
                    ro_mat = np.ascontiguousarray(ro_arr, dtype=np.float64)
                    assert ro_mat.shape == (nm_b, 2)
                temp = float(np.asarray(z["pr_temp"]).ravel()[0]) if "pr_temp" in z else 0.0
                self._pr = {
                    "n": ns,
                    "mu": np.ascontiguousarray(z["pr_mu"], dtype=np.float64),
                    "sd": np.ascontiguousarray(z["pr_sd"], dtype=np.float64),
                    "w": np.ascontiguousarray(z["pr_w"], dtype=np.float64),
                    "b": np.ascontiguousarray(z["pr_b"], dtype=np.float64).ravel(),
                    "ro": ro_mat,
                    "temp": temp,
                    "lthr": math.log(thr / (1.0 - thr)),
                }
                self._pbuf = np.empty((ns[-1], NF), dtype=np.float32)
                self._pr_def = [float(W[7]) for W in self.B.wl.Wf]
                self._pr_mwdef = [float(W[3]) for W in self.B.wl.Wf]
                self._pr_eps = 1e-6
                self._pr_nk = len(ns)
                if "pr_mw" in z:
                    mw = np.ascontiguousarray(z["pr_mw"], dtype=np.float64)
                    if mw.ndim == 2 and mw.shape == (2, nm_b) and np.isfinite(mw).all():
                        if "pr_eps" in z:
                            self._pr_eps = float(np.asarray(z["pr_eps"]).ravel()[0])
                        if "pr_nk" in z:
                            self._pr_nk = int(np.asarray(z["pr_nk"]).ravel()[0])
                        self._pr_mw = mw
                self._pn = 0
                self._pk = 0
        except Exception:
            self._pr = None
            self._pr_mw = None

    def _start(self):
        self.eng = None
        self.n = 0
        if self._pr is not None:
            self._pr_on = False
            self._pr_restore()

    def _pr_restore(self):
        try:
            for W, d in zip(self.B.wl.Wf, self._pr_def):
                W[7] = d
            if self._pr_mw is not None:
                for W, d in zip(self.B.wl.Wf, self._pr_mwdef):
                    W[3] = d
        except Exception:
            pass

    def _pr_setmw(self, sel, final):
        mw = self._pr_mw
        for i, W in enumerate(self.B.wl.Wf):
            t = self._pr_mwdef[i] if sel is None else float(mw[0, i] + (mw[1, i] - mw[0, i]) * sel)
            if abs(t) < 1e-8 and not final and (abs(mw[0, i]) >= 1e-8 or abs(mw[1, i]) >= 1e-8):
                t = self._pr_eps
            W[3] = t

    def _pr_begin(self):
        try:
            if self.eng is self.B and self.n <= self._pbuf.shape[0]:
                self._pbuf[:self.n] = self._wbuf[:self.n]
                self._pn = self.n
                self._pk = 0
                self._pr_on = True
                if self._pr_mw is not None:
                    self._pr_setmw(None, False)
        except Exception:
            self._pr_on = False
            self._pr_restore()

    def _pr_update(self):
        pr = self._pr
        k = self._pk
        n = pr["n"][k]
        with np.errstate(all="ignore"):
            xb = np.nan_to_num(self._pbuf[:n].astype(np.float16).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            m = xb.mean(axis=0)
            v = np.maximum((xb * xb).mean(axis=0) - m * m, 0.0)
            dd = np.abs(xb[1:] - xb[:-1])
            f = np.concatenate([m, np.sqrt(v), dd.sum(axis=0) / (n - 1), (dd > 1e-6).sum(axis=0) / (n - 1)])
            lg = float(((f - pr["mu"][k]) / pr["sd"][k]) @ pr["w"][k] + pr["b"][k])
        if math.isfinite(lg):
            temp = pr["temp"]
            if temp <= 0.0:
                sel = 1.0 if lg >= pr["lthr"] else 0.0
            else:
                s = max(-40.0, min(40.0, (lg - pr["lthr"]) / temp))
                sel = 1.0 / (1.0 + math.exp(-s))
            ro = pr["ro"]
            for idx, W in enumerate(self.B.wl.Wf):
                W[7] = float(ro[idx, 0] + (ro[idx, 1] - ro[idx, 0]) * sel)
            if self._pr_mw is not None and k < self._pr_nk:
                self._pr_setmw(sel, k >= self._pr_nk - 1)
            if self._pr_log is not None:
                self._pr_log.append((self.seq, n, lg, float(self.B.wl.Wf[0][7])))
            if self._pr_mw_log is not None:
                self._pr_mw_log.append((self.seq, n, lg, [round(float(W[3]), 6) for W in self.B.wl.Wf]))
        elif self._pr_mw is not None and k == self._pr_nk - 1:
            self._pr_setmw(None, True)
        self._pk = k + 1

    def _pr_row(self, state):
        try:
            pr = self._pr
            if self._pk < len(pr["n"]) and self._pn >= pr["n"][self._pk]:
                self._pr_update()
            if self._pn < self._pbuf.shape[0]:
                self._pbuf[self._pn] = state
                self._pn += 1
            elif self._pk >= len(pr["n"]):
                self._pr_on = False
        except Exception:
            self._pr_on = False
            self._pr_restore()

    def _exact_reg(self, xb=None):
        try:
            if self.rt_wq is None or self.n < 50:
                return None
            if xb is None:
                xb = np.nan_to_num(self._wbuf[:self.n].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            global _ERFC
            if _ERFC is None:
                _ERFC = np.vectorize(math.erfc, otypes=[np.float64])
            res = np.zeros(4)
            for bb, a in enumerate((22, 33, 74, 85)):
                P = 0.5 * _ERFC(-xb[:, a:a + 11] * 0.7071067811865476).astype(np.float64) * 99.0
                j = np.clip(np.floor(P), 0, 98).astype(np.int64)
                fr = P - j
                for rr in range(4):
                    q = self.rt_wq[rr]
                    n = (q[j] + fr * (q[j + 1] - q[j])) @ self.rt_VA[bb]
                    res[rr] += np.abs(n - np.rint(n)).mean() / 4.0
            o = np.argsort(res)
            b0, b1 = float(res[o[0]]), float(res[o[1]])
            if np.isfinite(res).all() and b0 < 0.10 and b1 >= 3.0 * b0:
                return int(o[0])
        except Exception:
            pass
        return None

    def _decide(self):
        if self._decide_fn is not None:
            reg = int(self._decide_fn(self._wbufp, self.n, self._mup, self._sdp, self._cwp, self._cbp, self._rt_wqp, self._rt_VAp))
        else:
            xb = np.nan_to_num(self._wbuf[:self.n].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            n = max(self.n, 1)
            nd = max(self.n - 1, 1)
            m = xb.sum(axis=0) / n
            v = np.maximum((xb * xb).sum(axis=0) / n - m * m, 0.0)
            if self.n > 1:
                dd = np.abs(xb[1:] - xb[:-1])
                sad = dd.sum(axis=0)
                sch = (dd > 1e-6).sum(axis=0)
            else:
                sad = np.zeros(NF)
                sch = np.zeros(NF)
            f = np.concatenate([m, np.sqrt(v), sad / nd, sch / nd])
            lg = ((f - self.mu) / self.sd) @ self.cw.T + self.cb
            reg = int(np.argmax(lg)) if np.isfinite(lg).all() else 0
            ex = self._exact_reg(xb)
            if ex is not None:
                reg = ex
        if reg == 3:
            eng = self.B
        elif reg == 0 and self.A0 is not None:
            eng = self.A0
        else:
            eng = self.A
        eng.reset()
        eng.set_reg(reg)
        return eng

    def predict(self, data_point):
        if data_point.seq_ix != self.seq:
            self.seq = data_point.seq_ix
            self._start()
        if self.eng is None:
            self._wbuf[self.n] = data_point.state
            self.n += 1
            if self.n < WARM and not data_point.need_prediction:
                return None
            self.eng = self._decide()
            if self._pr is not None:
                self._pr_begin()
            y = self.eng.step_batch(self._wbuf[:self.n], bool(data_point.need_prediction))
            return y.copy() if (data_point.need_prediction and y is not None) else None
        eng = self.eng
        if self._pr_on:
            self._pr_row(data_point.state)
        need = 1 if data_point.need_prediction else 0
        if eng._use_ctx:
            st = data_point.state
            if type(st) is np.ndarray and st.shape == (NF,):
                dt = st.dtype
                if dt == _F64 and st.strides == (8,) and eng._c_step_f64 is not None:
                    eng._c_step_f64(eng._ctx, st.ctypes.data, need)
                    return eng.out.copy() if need else None
                if dt == _F32 and st.strides == (4,) and eng._c_step_f32 is not None:
                    eng._c_step_f32(eng._ctx, st.ctypes.data, need)
                    return eng.out.copy() if need else None
            eng.xb[:] = st
            eng._c_step(eng._ctx, need)
            return eng.out.copy() if need else None
        if need:
            return eng.step(data_point.state).copy()
        eng.step_noop(data_point.state)
        return None
'''


_AUDIT_SUBPROC = """
import ctypes as C, importlib.util, os, sys
from pathlib import Path
import numpy as np

pkg_dir = Path(sys.argv[1])
mode = sys.argv[2]
sys.path.insert(0, str(pkg_dir))
import solution as sol

z = dict(np.load(pkg_dir / "weights.npz", allow_pickle=False))

def load_lib():
    so_p = os.environ.get("OVERRIDE_SO") or str(pkg_dir / "mgu16x_avx2.so")
    l = C.CDLL(so_p)
    sol._init_lib(l)
    return l

if mode == "dump":
    out_npz = sys.argv[3]
    lib = load_lib()
    res = {}
    for tag in sol._active_tags(z):
        e = sol._SideEng(lib, z, tag)
        res["streg_" + tag] = np.array([sol._selftest_reg(e, tag)], np.int32)
        regs = (3,) if tag == "b" else ((0,) if tag == "a0" else (0, 1, 2))
        for r in regs:
            e.set_reg(r)
            e.reset()
            preds = np.stack([e.step(x).copy() for x in z["ref_x"]])
            res[f"{tag}_r{r}"] = preds
        if tag == "b" and "pr_mw" in z and e.wl is not None:
            saved_w3 = [float(W[3]) for W in e.wl.Wf]
            eq_w = 1.0 / len(e.wl.Wf)
            for W in e.wl.Wf:
                W[3] = eq_w
            e.set_reg(3)
            e.reset()
            res["b_r3_all"] = np.stack([e.step(x).copy() for x in z["ref_x"]])
            for W, w0 in zip(e.wl.Wf, saved_w3):
                W[3] = w0
    np.savez(out_npz, **res)
elif mode == "check_fast":
    orig_npz = sys.argv[3]
    orig = dict(np.load(orig_npz, allow_pickle=False))
    lib = load_lib()
    tags = sol._active_tags(z)
    for tag in tags:
        e = sol._SideEng(lib, z, tag)
        st_r = sol._selftest_reg(e, tag)
        regs = (3,) if tag == "b" else ((0,) if tag == "a0" else (0, 1, 2))
        for r in regs:
            e.set_reg(r)
            e.reset()
            p_step = np.stack([e.step(x).copy() for x in z["ref_x"]])
            assert np.isfinite(p_step).all(), f"Non-finite in {tag} r{r}"
            ref_orig = orig[f"{tag}_r{r}"]
            diff_orig = float(np.abs(p_step - ref_orig).max())
            # Also check end of step_batch vs step
            e.reset()
            p_last = e.step_batch(np.ascontiguousarray(z["ref_x"], dtype=np.float32), 1)
            diff_batch = float(np.abs(p_last - p_step[-1]).max())
            # Also check step_batch with subset length T=99 and last_need_out=0 then continuing with step
            e.reset()
            e.step_batch(np.ascontiguousarray(z["ref_x"][:99], dtype=np.float32), 0)
            p_cont = []
            for x in z["ref_x"][99:]:
                p_cont.append(e.step(x).copy())
            diff_cont = float(np.abs(np.stack(p_cont) - p_step[99:]).max())
            print(f"PARITY {tag}_r{r}: vs_orig={diff_orig:.6e} batch300_vs_step={diff_batch:.6e} batch99_noop_cont={diff_cont:.6e}")
            tol_orig = 8e-2
            assert diff_orig <= tol_orig, f"{tag}_r{r} diff_orig {diff_orig} > {tol_orig}"
            assert diff_batch < 1e-7, f"{tag}_r{r} diff_batch {diff_batch} >= 1e-7"
            assert diff_cont < 1e-7, f"{tag}_r{r} diff_cont {diff_cont} >= 1e-7"
            if r == st_r:
                z["ref_" + tag] = p_step.astype(np.float32)
        if tag == "b" and "pr_mw" in z and "b_r3_all" in orig and e.wl is not None:
            saved_w3 = [float(W[3]) for W in e.wl.Wf]
            eq_w = 1.0 / len(e.wl.Wf)
            for W in e.wl.Wf:
                W[3] = eq_w
            e.set_reg(3)
            e.reset()
            p_step = np.stack([e.step(x).copy() for x in z["ref_x"]])
            assert np.isfinite(p_step).all(), "Non-finite in b_r3_all"
            diff_orig = float(np.abs(p_step - orig["b_r3_all"]).max())
            e.reset()
            p_last = e.step_batch(np.ascontiguousarray(z["ref_x"], dtype=np.float32), 1)
            diff_batch = float(np.abs(p_last - p_step[-1]).max())
            e.reset()
            e.step_batch(np.ascontiguousarray(z["ref_x"][:99], dtype=np.float32), 0)
            p_cont = [e.step(x).copy() for x in z["ref_x"][99:]]
            diff_cont = float(np.abs(np.stack(p_cont) - p_step[99:]).max())
            print(f"PARITY b_r3_all: vs_orig={diff_orig:.6e} batch300_vs_step={diff_batch:.6e} batch99_noop_cont={diff_cont:.6e}")
            assert diff_orig <= 8e-2, f"b_r3_all diff_orig {diff_orig} > 8e-2"
            assert diff_batch < 1e-7, f"b_r3_all diff_batch {diff_batch} >= 1e-7"
            assert diff_cont < 1e-7, f"b_r3_all diff_cont {diff_cont} >= 1e-7"
            for W, w0 in zip(e.wl.Wf, saved_w3):
                W[3] = w0
    # Save updated ref_a / ref_b
    np.savez(pkg_dir / "weights.npz", **z)
elif mode == "selftest":
    lib = load_lib()
    ok = sol._selftest(lib, z, tol=5e-3)
    errs = {}
    for tag in sol._active_tags(z):
        e = sol._SideEng(lib, z, tag)
        e.set_reg(sol._selftest_reg(e, tag))
        e.reset()
        out = np.stack([e.step(x).copy() for x in z["ref_x"]])
        errs[tag] = float(np.abs(out - z["ref_" + tag]).max())
    vnni = lib.wlob5_has_vnni() if hasattr(lib, "wlob5_has_vnni") else -1
    print(f"SELFTEST env_no_vnni={os.environ.get('WLOB_NO_VNNI', '0')} has_vnni={vnni} ok={ok} errs={errs}")
    assert ok and max(errs.values()) == 0.0, f"Selftest failed: {errs}"
elif mode == "pm_e2e":
    # Instantiate PredictionModel cleanly and verify end-to-end rollout across warmups
    pm = sol.PredictionModel()
    class _DP:
        __slots__ = ("seq_ix", "step_in_seq", "state", "need_prediction")
        def __init__(self, s, k, x, np_):
            self.seq_ix = s; self.step_in_seq = k; self.state = x; self.need_prediction = np_
    ref_x = z["ref_x"]
    outs = []
    for k in range(len(ref_x)):
        y = pm.predict(_DP(10, k, ref_x[k], k >= 99))
        if k < 99:
            assert y is None, f"Expected None at k={k}"
        else:
            assert y is not None and y.shape == (2,) and y.dtype == np.float32 and np.isfinite(y).all()
            outs.append(y)
    # Also test early need_prediction=True before k=99
    y_early = pm.predict(_DP(11, 0, ref_x[0], False))
    assert y_early is None
    y_early2 = pm.predict(_DP(11, 1, ref_x[1], True))
    assert y_early2 is not None and y_early2.shape == (2,) and np.isfinite(y_early2).all()
    # Verify C wlob5_decide_reg parity and SideCtx vs Python fallback
    pm_py = sol.PredictionModel()
    pm_py._decide_fn = None
    outs_py = []
    for k in range(len(ref_x)):
        y_py = pm_py.predict(_DP(12, k, ref_x[k], k >= 99))
        if k >= 99:
            assert y_py is not None and y_py.shape == (2,) and y_py.dtype == np.float32
            outs_py.append(y_py)
    assert len(outs_py) == len(outs)
    py_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(outs, outs_py))
    assert py_diff == 0.0, f"pm vs pm_py mismatch: {py_diff}"
    for n_chk in (min(len(ref_x), 99), min(len(ref_x), 50)):
        pm._wbuf[:n_chk] = ref_x[:n_chk]
        pm_py._wbuf[:n_chk] = ref_x[:n_chk]
        pm.n = n_chk
        pm_py.n = n_chk
        assert pm._decide().reg == pm_py._decide().reg, f"decide_reg mismatch at n={n_chk}"
    pm._rt_wqp = sol.PD()
    pm._rt_VAp = sol.PD()
    pm_py.rt_wq = None
    pm_py.rt_VA = None
    n99 = min(len(ref_x), 99)
    pm._wbuf[:n99] = ref_x[:n99]
    pm_py._wbuf[:n99] = ref_x[:n99]
    pm.n = n99
    pm_py.n = n99
    assert pm._decide().reg == pm_py._decide().reg, "decide_reg NULL rt_wq mismatch"
    pm_nc = sol.PredictionModel()
    for eng_ in (pm_nc.A0, pm_nc.A, pm_nc.B):
        if eng_ is not None:
            eng_._use_ctx = False
    outs_nc = []
    for k in range(len(ref_x)):
        y_nc = pm_nc.predict(_DP(13, k, ref_x[k], k >= 99))
        if k >= 99:
            outs_nc.append(y_nc)
    nc_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(outs, outs_nc))
    assert nc_diff <= 1e-6, f"ctx vs no-ctx mismatch: {nc_diff}"
    pm_f64 = sol.PredictionModel()
    ref_x_f64 = np.ascontiguousarray(ref_x, dtype=np.float64)
    outs_f64 = []
    for k in range(len(ref_x_f64)):
        y_64 = pm_f64.predict(_DP(14, k, ref_x_f64[k], k >= 99))
        if k >= 99:
            assert y_64 is not None and y_64.shape == (2,) and y_64.dtype == np.float32
            outs_f64.append(y_64)
    f64_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(outs, outs_f64))
    assert f64_diff == 0.0, f"f64 vs f32 mismatch: {f64_diff}"
    print(f"PM_E2E_OK len={len(outs)} y_last={outs[-1].tolist()} py_diff={py_diff} nc_diff={nc_diff} f64_diff={f64_diff}")
"""


def run_subproc(cmd_args, env_extra=None):
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    p = subprocess.run(cmd_args, capture_output=True, text=True, env=env)
    if p.stdout:
        print(p.stdout.rstrip())
    if p.stderr:
        print(p.stderr.rstrip(), file=sys.stderr)
    if p.returncode != 0:
        raise RuntimeError(f"Subprocess failed ({p.returncode}): {' '.join(cmd_args)}")


def _u16_bits_host(arr):
    a = np.ascontiguousarray(arr)
    return a.view(np.uint16) if a.dtype == np.float16 else a.astype(np.uint16, copy=False)


def compress_wlob5_weights(npz_path):
    """K2 offline optimization: lossless dead-head zeroing + block-64 int8 packing on fp16_sp==0 wlob5 weights."""
    z = dict(np.load(npz_path, allow_pickle=False))
    has_a0 = ("a0_dims" in z or "a0_wdims" in z or ("a0_mix" in z and "w_wdims" in z))
    zero_elems = 0
    orig_wh_bytes = 0
    comp_wh_bytes = 0
    for tag in ("a0", "a", "b", "w"):
        if (tag + "_wdims") not in z:
            continue
        dims = z[tag + "_wdims"].astype(np.int32)
        if tag == "b":
            allowed_regs = {3}
        elif tag == "a0":
            allowed_regs = {0}
        elif tag == "a":
            allowed_regs = {1, 2} if has_a0 else {0, 1, 2}
        else:
            allowed_regs = {0, 1, 2, 3}
        for i in range(len(dims)):
            k = f"{tag}_wh{i}"
            wf = z[f"{tag}_wf{i}"].astype(np.float32)
            wh_u16 = _u16_bits_host(z[k]).copy()
            orig_wh_bytes += wh_u16.nbytes
            wh_f16 = wh_u16.view(np.float16)
            d, fp16_sp, hz, ver = int(dims[i, 0]), int(dims[i, 7]), int(dims[i, 10]), int(dims[i, 12])
            if ver == 5:
                hrows = (hz * 94 + hz) if hz > 0 else 94
                hd = wh_f16[-4 * hrows * d:].reshape(4, hrows, d)
                for r in range(4):
                    if (r not in allowed_regs) or (abs(float(wf[r])) < 1e-8 and not ("pr_w" in z and tag == "b" and r == 3)):
                        zero_elems += int(np.count_nonzero(hd[r]))
                        hd[r, :, :] = 0
                    elif hz > 0 and fp16_sp == 0 and abs(float(wf[4 + r])) < 1e-8 and not ("pr_w" in z and tag == "b" and r == 3):
                        for bt in range(2 * hz):
                            sl = hd[r, bt * 47 : bt * 47 + 15, :]
                            zero_elems += int(np.count_nonzero(sl))
                            sl[:] = 0
            if fp16_sp == 0:
                n = wh_f16.size
                pad = (-n) % 64
                arr = np.pad(wh_f16.astype(np.float32), (0, pad)) if pad else wh_f16.astype(np.float32)
                blk = arr.reshape(-1, 64)
                sc_f16 = (np.max(np.abs(blk), axis=1) / 127.0).astype(np.float16)
                sc_f32 = sc_f16.astype(np.float32)[:, None]
                q8 = np.where(sc_f32 > 0.0, np.clip(np.rint(blk / np.where(sc_f32 > 0.0, sc_f32, 1.0)), -127.0, 127.0), 0.0).astype(np.int8).ravel()
                del z[k]
                z[k + "_q8"] = q8
                z[k + "_sc"] = sc_f16
                z[k + "_n"] = np.array(n, dtype=np.int32)
                comp_wh_bytes += q8.nbytes + sc_f16.nbytes + 4
            else:
                z[k] = wh_u16
                comp_wh_bytes += wh_u16.nbytes
    np.savez(npz_path, **z)
    print(f"K2_PACK: zeroed_nonzero={zero_elems} raw_wh={orig_wh_bytes/1e6:.2f}MB -> packed_wh={comp_wh_bytes/1e6:.2f}MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_zip", required=True)
    ap.add_argument("--out_zip", required=True)
    ap.add_argument("--mg_c", default="/workspace/cx/agy_exp/mgu16x_fast.c")
    ap.add_argument("--wl_c", default="/workspace/cx/agy_exp/wlob5_fast_v6.c")
    args = ap.parse_args()

    work = Path(f"/dev/shm/agy_day/sub/_repack_{os.getpid()}")
    so_work = Path(f"/tmp/_repack_so_{os.getpid()}")
    orig_dir = work / "orig"
    fast_dir = work / "fast"
    audit_py = work / "_audit.py"
    orig_preds = work / "orig_preds.npz"
    orig_so = so_work / "orig.so"
    fast_so = so_work / "mgu16x_avx2.so"

    try:
        orig_dir.mkdir(parents=True, exist_ok=True)
        fast_dir.mkdir(parents=True, exist_ok=True)
        so_work.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.in_zip, "r") as zf:
            zf.extractall(orig_dir)

        audit_py.write_text(_AUDIT_SUBPROC)

        # Ensure orig .so is on exec-capable /tmp
        if (orig_dir / "mgu16x_avx2.so").exists():
            shutil.copy2(orig_dir / "mgu16x_avx2.so", orig_so)
        else:
            subprocess.run(
                ["gcc", "-O3", "-mavx2", "-mfma", "-mf16c", "-ffast-math", "-shared", "-fPIC",
                 "-o", str(orig_so), str(orig_dir / "mgu16x.c"), str(orig_dir / "wlob5_c.c"), "-lm"],
                check=True,
            )

        # Dump baseline reference outputs on all tags/regimes from original package
        print(f"--- Dumping baseline predictions from {args.in_zip} ---")
        run_subproc([sys.executable, str(audit_py), str(orig_dir), "dump", str(orig_preds)], env_extra={"OVERRIDE_SO": str(orig_so)})

        # Stage fast package + apply K2 weight compression
        shutil.copy2(args.mg_c, fast_dir / "mgu16x.c")
        shutil.copy2(args.wl_c, fast_dir / "wlob5_c.c")
        shutil.copy2(orig_dir / "weights.npz", fast_dir / "weights.npz")
        compress_wlob5_weights(fast_dir / "weights.npz")
        (fast_dir / "solution.py").write_text(SOLUTION_PY)

        subprocess.run(
            ["gcc", "-O3", "-mavx2", "-mfma", "-mf16c", "-ffast-math", "-shared", "-fPIC",
             "-o", str(fast_so), str(fast_dir / "mgu16x.c"), str(fast_dir / "wlob5_c.c"), "-lm"],
            check=True,
        )

        # Check parity against original and update ref_a/ref_b
        print("--- Verifying parity & batch equivalence ---")
        run_subproc([sys.executable, str(audit_py), str(fast_dir), "check_fast", str(orig_preds)], env_extra={"OVERRIDE_SO": str(fast_so)})

        # Self-test native and AVX2 forced (must be 0.00000 on both)
        print("--- Self-testing native & WLOB_NO_VNNI=1 ---")
        run_subproc([sys.executable, str(audit_py), str(fast_dir), "selftest"], env_extra={"OVERRIDE_SO": str(fast_so)})
        run_subproc([sys.executable, str(audit_py), str(fast_dir), "selftest"], env_extra={"WLOB_NO_VNNI": "1", "OVERRIDE_SO": str(fast_so)})

        # End-to-end PredictionModel + gcc fallback check in exec-capable /tmp dir
        print("--- Testing PredictionModel & gcc fallback ---")
        pm_dir = so_work / "pm"
        pm_dir.mkdir(parents=True, exist_ok=True)
        for name in ("solution.py", "weights.npz", "mgu16x.c", "wlob5_c.c"):
            shutil.copy2(fast_dir / name, pm_dir / name)
        shutil.copy2(fast_so, pm_dir / "mgu16x_avx2.so")
        try:
            run_subproc([sys.executable, str(audit_py), str(pm_dir), "pm_e2e"])
            os.remove(pm_dir / "mgu16x_avx2.so")
            run_subproc([sys.executable, str(audit_py), str(pm_dir), "pm_e2e"])
        finally:
            shutil.rmtree(pm_dir, ignore_errors=True)

        # Write output zip cleanly
        out_zip = Path(args.out_zip)
        out_zip.parent.mkdir(parents=True, exist_ok=True)
        out_tmp = out_zip.with_suffix(".zip.tmp")
        with zipfile.ZipFile(out_tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for name in ("solution.py", "weights.npz", "mgu16x.c", "wlob5_c.c"):
                zf.write(fast_dir / name, arcname=name)
            zf.write(fast_so, arcname="mgu16x_avx2.so")
        os.replace(out_tmp, out_zip)
        sz_mb = out_zip.stat().st_size / (1024 * 1024)
        print(f"BUILT {out_zip} ({sz_mb:.2f} MB)")
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(so_work, ignore_errors=True)


if __name__ == "__main__":
    main()
