"""Universal submission packager for WorldLOB2Net (pure WLOB2 or per-regime hybrid WLOB2 + RT91ab/RT92ab2 mgu16x).
Compiles mgu16x.c + wlob2_c.c as two separate translation units into a single mgu16x_avx2.so
(zero static symbol collisions), generates reference outputs for _selftest, and writes a ready-to-score .zip.

Usage examples:
  # Pure WLOB2 (1x WLOB2R + 1x WLOB2M sharing 1x WorldLOB2Frontend) on both Side A and Side B:
  /venv/main/bin/python3 /workspace/cx/agy_exp/build_wlob2_sub.py \
    /workspace/cx/agy_exp/sub_rt93 /workspace/submission_RT93_wlob2.zip \
    --WA ckA_R.pt:0.5,0.5,0.5 ckA_M.pt:0.5,0.5,0.5 --mix_a 1.0 \
    --WB ckB_R.pt:0.5 ckB_M.pt:0.5 --mix_b 1.0

  # Per-regime hybrid on Side A (e.g. 0.50,0.75,0.75 WLOB2 + RT91ab) and pure WLOB2 on Side B:
  /venv/main/bin/python3 /workspace/cx/agy_exp/build_wlob2_sub.py \
    /workspace/cx/agy_exp/sub_rt93h /workspace/submission_RT93h_wlob2.zip \
    --WA ckA_R.pt:0.5,0.5,0.5 ckA_M.pt:0.5,0.5,0.5 --mix_a 0.50,0.75,0.75 \
    --WB ckB_R.pt:0.5 ckB_M.pt:0.5 --mix_b 1.0
"""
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
from agy_exp.pack_wlob2 import build_fe2_tables, pack_wlob2_model

SOLUTION_PY = '''"""Alfa Connectome submission: regime-routed WorldLOB2Net + optional mgu16x AVX2/F16C C inference."""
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


class _WLOB2Eng:
    def __init__(self, lib, z, tag):
        P = C.POINTER(C.c_float); PH = C.POINTER(C.c_uint16)
        dims = z[tag + "_wdims"].astype(np.int32); self.nm = len(dims)
        self.um_var = int(z[tag + "_wumvar"]) if (tag + "_wumvar") in z else 3
        self.hdr = np.ascontiguousarray(dims.ravel())
        self.dscale = np.ascontiguousarray(z[tag + "_wdscale"], np.float32)
        self.ft_d = np.ascontiguousarray(z["wlob2_ft_d"], np.float64)
        self.ft_pnl = np.ascontiguousarray(z["wlob2_ft_pnl"], np.float32)
        self.fe_s = np.zeros(384, np.float64)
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
        self.f = lib.wlob2_step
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
                self.wl = _WLOB2Eng(lib, z, tag)
            elif shared_wl is not None:
                self.wl = shared_wl
            else:
                self.wl = _WLOB2Eng(lib, z, "w")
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
    l.wlob2_step.restype = None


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
        z = np.load(HERE / "weights.npz"); self._tmp = tempfile.mkdtemp(prefix="wlob2_"); lib = None
        for so in [HERE / "mgu16x_avx2.so"]:
            try:
                l = C.CDLL(str(so)); _init_lib(l)
                if _selftest(l, z):
                    lib = l; break
                if hasattr(l, "mg_q8_reset"): l.mg_q8_reset()
                if hasattr(l, "wlob2_q8_reset"): l.wlob2_q8_reset()
            except Exception:
                pass
        if lib is None:
            so = Path(self._tmp) / "mgu16x.so"
            subprocess.run(["gcc", "-O3", "-mavx2", "-mfma", "-mf16c", "-ffast-math", "-shared", "-fPIC", "-o", str(so), str(HERE / "mgu16x.c"), str(HERE / "wlob2_c.c"), "-lm"], capture_output=True, timeout=180)
            l = C.CDLL(str(so)); _init_lib(l)
            if not _selftest(l, z):
                raise RuntimeError("C kernel self-test failed")
            lib = l
        if hasattr(lib, "mg_q8_reset"): lib.mg_q8_reset()
        if hasattr(lib, "wlob2_q8_reset"): lib.wlob2_q8_reset()
        shared_wl = _WLOB2Eng(lib, z, "w") if ("w_wdims" in z) else None
        has_a0 = "a0" in _active_tags(z)
        self.A0 = _SideEng(lib, z, "a0", shared_wl=shared_wl) if has_a0 else None
        self.A = _SideEng(lib, z, "a", shared_wl=shared_wl)
        self.B = _SideEng(lib, z, "b", shared_wl=shared_wl)
        self.mu = z["clf_mu"].astype(np.float64); self.sd = z["clf_sd"].astype(np.float64); self.cw = z["clf_coef"].astype(np.float64); self.cb = z["clf_b"].astype(np.float64)
        self.seq = None

    def _start(self):
        if self.A0 is not None: self.A0.reset()
        self.A.reset(); self.B.reset(); self.eng = None; self.n = 0; self.prev = None; self.buf = []
        self.s1 = np.zeros(NF); self.s2 = np.zeros(NF); self.sad = np.zeros(NF); self.sch = np.zeros(NF)

    def _decide(self):
        n = max(self.n, 1); nd = max(self.n - 1, 1); m = self.s1 / n; v = np.maximum(self.s2 / n - m * m, 0.0)
        f = np.concatenate([m, np.sqrt(v), self.sad / nd, self.sch / nd]); lg = ((f - self.mu) / self.sd) @ self.cw.T + self.cb
        reg = int(np.argmax(lg)) if np.isfinite(lg).all() else 0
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
            if self.n >= WARM or data_point.need_prediction:
                self.eng = self._decide()
            self.buf.append(np.array(x, dtype=np.float32))
            if self.eng is None:
                return None
            for xb in self.buf:
                y = self.eng.step(xb)
            self.buf = []
            return y.copy() if data_point.need_prediction else None
        y = self.eng.step(x)
        return y.copy() if data_point.need_prediction else None
'''


def _parse_mix(mstr, is_b):
    vals = [float(v) for v in str(mstr).split(',')]
    if len(vals) == 1:
        return np.full(4, vals[0], dtype=np.float32)
    if len(vals) == 3 and not is_b:
        return np.array([vals[0], vals[1], vals[2], 0.0], dtype=np.float32)
    assert len(vals) == 4, f"Expected 1, 3, or 4 floats for mix, got {mstr}"
    return np.asarray(vals, dtype=np.float32)


def parse_wlob2_specs(specs, is_b):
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
        pks.append(pack_wlob2_model(ck['sd'], ck['cfg'], mw_by_reg=mw, fp16_spatial=0))
    return dscale_ref, um_var_ref, pks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('outdir')
    ap.add_argument('zip_path')
    ap.add_argument('--base_zip', default='/workspace/submission_RT91ab_teachAB_F2_int8.zip')
    ap.add_argument('--W', nargs='*', default=[], help='Shared WLOB2 pool specs ck.pt:w0,w1,w2,w3')
    ap.add_argument('--WA0', nargs='*', default=[])
    ap.add_argument('--WA', nargs='*', default=[])
    ap.add_argument('--WB', nargs='*', default=[])
    ap.add_argument('--mix_a0', default='0.0')
    ap.add_argument('--mix_a', default='0.0')
    ap.add_argument('--mix_b', default='0.0')
    ap.add_argument('--mg_b_keep', default='all', help='all or comma-separated indices into base b_dims (e.g. 2 for LX)')
    ap.add_argument('--keep_base_a0', type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    with zipfile.ZipFile(args.base_zip) as zf:
        z = dict(np.load(io.BytesIO(zf.read('weights.npz'))))
        mg_c = zf.read('mgu16x.c').decode()
    if not args.WA0 and not args.keep_base_a0:
        for k in [k for k in list(z.keys()) if k.startswith('a0_') or k == 'ref_a0']:
            z.pop(k, None)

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

    wlob2_c = open('/workspace/cx/agy_exp/wlob2_c.c').read()
    open(os.path.join(args.outdir, 'mgu16x.c'), 'w').write(mg_c)
    open(os.path.join(args.outdir, 'wlob2_c.c'), 'w').write(wlob2_c)
    open(os.path.join(args.outdir, 'solution.py'), 'w').write(SOLUTION_PY)

    so_path = os.path.join(args.outdir, 'mgu16x_avx2.so')
    subprocess.run(
        ['gcc', '-O3', '-mavx2', '-mfma', '-mf16c', '-ffast-math', '-shared', '-fPIC', '-o', so_path,
         os.path.join(args.outdir, 'mgu16x.c'), os.path.join(args.outdir, 'wlob2_c.c'), '-lm'],
        check=True
    )

    ft_d, ft_pnl = build_fe2_tables()
    z['wlob2_ft_d'] = ft_d
    z['wlob2_ft_pnl'] = ft_pnl

    if args.W:
        ds, umv, pks = parse_wlob2_specs(args.W, False)
        z['w_wumvar'] = np.int32(umv)
        z['w_wdscale'] = ds
        z['w_wdims'] = np.stack([p[0] for p in pks]).astype(np.int32)
        for i, (_, wf, wh) in enumerate(pks):
            z[f'w_wf{i}'] = wf
            z[f'w_wh{i}'] = wh
        for tag, mix_s, is_b in [
            ('a0', args.mix_a0, False),
            ('a', args.mix_a, False),
            ('b', args.mix_b, True),
        ]:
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
            ds, umv, pks = parse_wlob2_specs(specs, is_b)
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
        if hasattr(lib, 'wlob2_q8_reset'): lib.wlob2_q8_reset()

    np.savez_compressed(os.path.join(args.outdir, 'weights.npz'), **z)
    ok = sol._selftest(lib, dict(np.load(os.path.join(args.outdir, 'weights.npz'))))
    assert ok, 'Self-test failed!'

    with zipfile.ZipFile(args.zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zout:
        for fn in ('solution.py', 'weights.npz', 'mgu16x.c', 'wlob2_c.c', 'mgu16x_avx2.so'):
            zout.write(os.path.join(args.outdir, fn), arcname=fn)
    mb_sz = os.path.getsize(args.zip_path) / (1024 * 1024)
    print(f'BUILT {args.zip_path} ({mb_sz:.2f} MB) tags={tags} selftest={ok}')
    assert mb_sz < 20.0, f'Zip exceeds 20 MB limit: {mb_sz:.2f} MB'


if __name__ == '__main__':
    main()
