"""Universal submission packager for WorldLOBNet (pure WLOB or hybrid WLOB + RT92 mgu16x).
Compiles mgu16x.c + wlob_c.c as two separate translation units into a single mgu16x_avx2.so
(zero static symbol collisions), generates reference outputs for _selftest, and writes a ready-to-score .zip.

Usage examples:
  # Pure WLOB on both Side A (r0,r1,r2) and Side B (r3):
  python build_wlob_sub.py /workspace/cx/agy_exp/sub_rt93 /workspace/submission_RT93_wlob.zip \
    --WA ckA1.pt:0.5,0.5,0.5 ckA2.pt:0.5,0.5,0.5 --mix_a 1.0 \
    --WB ckB1.pt:0.5 ckB2.pt:0.5 --mix_b 1.0

  # Hybrid 60% WLOB + 40% RT92ab2 on Side A and Side B:
  python build_wlob_sub.py /workspace/cx/agy_exp/sub_rt93h /workspace/submission_RT93h_hyb.zip \
    --WA ckA1.pt:1.0,1.0,1.0 --mix_a 0.6 \
    --WB ckB1.pt:1.0 --mix_b 0.6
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
from agy_exp.pack_wlob import build_fe_tables, pack_wlob_model

SOLUTION_PY = '''"""Alfa Connectome submission: regime-routed WorldLOBNet + optional mgu16x AVX2/F16C C inference."""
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
        self.qtd = [(int(i), 112 + int(dims[int(i)][9]), np.ascontiguousarray(z["%s_qcs_%d" % (tag, int(i))], np.float32), np.ascontiguousarray(z["%s_qms_%d" % (tag, int(i))], np.float32)) for i in z[tag + "_qtd"]] if (tag + "_qtd") in z else []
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


class _WLOBEng:
    def __init__(self, lib, z, tag):
        P = C.POINTER(C.c_float); PH = C.POINTER(C.c_uint16)
        dims = z[tag + "_wdims"].astype(np.int32); self.nm = len(dims)
        self.hdr = np.ascontiguousarray(dims.ravel())
        self.dscale = np.ascontiguousarray(z[tag + "_wdscale"], np.float32)
        self.ft_d = np.ascontiguousarray(z["wlob_ft_d"], np.float64)
        self.ft_i = np.ascontiguousarray(z["wlob_ft_i"], np.int32)
        self.fe_s = np.zeros(430, np.float64)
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
        self.ftip = self.ft_i.ctypes.data_as(C.POINTER(C.c_int32))
        self.fesp = self.fe_s.ctypes.data_as(C.POINTER(C.c_double))
        self.hp = self.hdr.ctypes.data_as(C.POINTER(C.c_int32))
        self.xp = self.xb.ctypes.data_as(P); self.op = self.out.ctypes.data_as(P)
        self.f = lib.wlob_step
        self.reg = 3 if tag == "b" else 0
        self.reset()

    def set_reg(self, r):
        self.reg = int(r)

    def reset(self):
        self.fe_s.fill(0.0); self.fe_s[0] = 1.0
        for s in self.S: s.fill(0.0)

    def step(self, x):
        self.xb[:] = x
        self.f(self.nm, self.reg, self.dsp, self.ftdp, self.ftip, self.fesp, self.hp, self.Wfp, self.Whp, self.Sp, self.xp, self.op)
        return self.out


class _SideEng:
    def __init__(self, lib, z, tag):
        self.mix = float(z[tag + "_mix"]) if (tag + "_mix") in z else 0.0
        self.mg = _MGEng(lib, z, tag) if ((tag + "_dims") in z and self.mix < 1.0 - 1e-7) else None
        self.wl = _WLOBEng(lib, z, tag) if ((tag + "_wdims") in z and self.mix > 1e-7) else None
        self.out = np.zeros(2, np.float32)

    def set_reg(self, r):
        if self.mg is not None: self.mg.set_reg(r)
        if self.wl is not None: self.wl.set_reg(r)

    def reset(self):
        if self.mg is not None: self.mg.reset()
        if self.wl is not None: self.wl.reset()

    def step(self, x):
        if self.mg is not None and self.wl is not None:
            ym = self.mg.step(x); yw = self.wl.step(x)
            self.out[0] = (1.0 - self.mix) * ym[0] + self.mix * yw[0]
            self.out[1] = (1.0 - self.mix) * ym[1] + self.mix * yw[1]
            return self.out
        if self.wl is not None:
            return self.wl.step(x)
        return self.mg.step(x)


def _selftest(lib, z):
    try:
        tags = tuple(t for t in ("a0", "a", "b") if ((t + "_dims") in z or (t + "_wdims") in z))
        for tag in tags:
            e = _SideEng(lib, z, tag)
            out = np.stack([e.step(x).copy() for x in z["ref_x"]])
            if not (np.isfinite(out).all() and np.abs(out - z["ref_" + tag]).max() < 5e-3):
                return False
        return True
    except Exception:
        return False


class PredictionModel:
    def __init__(self):
        z = np.load(HERE / "weights.npz"); self._tmp = tempfile.mkdtemp(prefix="wlob_"); lib = None
        for so in [HERE / "mgu16x_avx2.so"]:
            try:
                l = C.CDLL(str(so)); l.mg_step.restype = None; l.mg_spread.restype = C.c_int; l.wlob_step.restype = None
                if _selftest(l, z):
                    lib = l; break
                if hasattr(l, "mg_q8_reset"): l.mg_q8_reset()
                if hasattr(l, "wlob_q8_reset"): l.wlob_q8_reset()
            except Exception:
                pass
        if lib is None:
            so = Path(self._tmp) / "mgu16x.so"
            subprocess.run(["gcc", "-O3", "-mavx2", "-mfma", "-mf16c", "-ffast-math", "-shared", "-fPIC", "-o", str(so), str(HERE / "mgu16x.c"), str(HERE / "wlob_c.c"), "-lm"], capture_output=True, timeout=180)
            l = C.CDLL(str(so)); l.mg_step.restype = None; l.mg_spread.restype = C.c_int; l.wlob_step.restype = None
            if not _selftest(l, z):
                raise RuntimeError("C kernel self-test failed")
            lib = l
        if hasattr(lib, "mg_q8_reset"): lib.mg_q8_reset()
        if hasattr(lib, "wlob_q8_reset"): lib.wlob_q8_reset()
        has_a0 = ("a0_dims" in z) or ("a0_wdims" in z)
        self.A0 = _SideEng(lib, z, "a0") if has_a0 else None
        self.A = _SideEng(lib, z, "a")
        self.B = _SideEng(lib, z, "b")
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


def parse_wlob_specs(specs, is_b):
    pks = []
    dscale_ref = None
    for sp in specs:
        ck_path, wstr = sp.split(':')
        ws = [float(v) for v in wstr.split(',')]
        if is_b:
            mw = (ws[0], ws[0], ws[0], ws[0])
        else:
            mw = (ws[0], ws[0], ws[0], 0.0) if len(ws) == 1 else (ws[0], ws[1], ws[2], 0.0)
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        ds = np.asarray(ck['dscale'], dtype=np.float32)
        if dscale_ref is None:
            dscale_ref = ds
        pks.append(pack_wlob_model(ck['sd'], ck['cfg'], mw_by_reg=mw, fp16_spatial=0))
    return dscale_ref, pks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('outdir')
    ap.add_argument('zip_path')
    ap.add_argument('--base_zip', default='/workspace/submission_RT92ab2_unmir_zhead_qpx12_AB_int8.zip')
    ap.add_argument('--WA0', nargs='*', default=[])
    ap.add_argument('--WA', nargs='*', default=[])
    ap.add_argument('--WB', nargs='*', default=[])
    ap.add_argument('--mix_a0', type=float, default=0.0)
    ap.add_argument('--mix_a', type=float, default=0.0)
    ap.add_argument('--mix_b', type=float, default=0.0)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    with zipfile.ZipFile(args.base_zip) as zf:
        z = dict(np.load(io.BytesIO(zf.read('weights.npz'))))
        mg_c = zf.read('mgu16x.c').decode()

    wlob_c = open('/workspace/cx/agy_exp/wlob_c.c').read()
    open(os.path.join(args.outdir, 'mgu16x.c'), 'w').write(mg_c)
    open(os.path.join(args.outdir, 'wlob_c.c'), 'w').write(wlob_c)
    open(os.path.join(args.outdir, 'solution.py'), 'w').write(SOLUTION_PY)

    so_path = os.path.join(args.outdir, 'mgu16x_avx2.so')
    subprocess.run(
        ['gcc', '-O3', '-mavx2', '-mfma', '-mf16c', '-ffast-math', '-shared', '-fPIC', '-o', so_path,
         os.path.join(args.outdir, 'mgu16x.c'), os.path.join(args.outdir, 'wlob_c.c'), '-lm'],
        check=True
    )

    ft_d, ft_i = build_fe_tables()
    z['wlob_ft_d'] = ft_d
    z['wlob_ft_i'] = ft_i

    for tag, specs, mix, is_b in [('a0', args.WA0, args.mix_a0, False), ('a', args.WA, args.mix_a, False), ('b', args.WB, args.mix_b, True)]:
        if specs:
            ds, pks = parse_wlob_specs(specs, is_b)
            z[f'{tag}_mix'] = np.float32(mix)
            z[f'{tag}_wdscale'] = ds
            z[f'{tag}_wdims'] = np.stack([p[0] for p in pks]).astype(np.int32)
            for i, (_, wf, wh) in enumerate(pks):
                z[f'{tag}_wf{i}'] = wf
                z[f'{tag}_wh{i}'] = wh
            if mix >= 1.0 - 1e-7:
                for k in [k for k in list(z.keys()) if k.startswith(f'{tag}_') and not k.startswith((f'{tag}_w', f'{tag}_mix'))]:
                    z.pop(k, None)

    spec = importlib.util.spec_from_file_location('sol', os.path.join(args.outdir, 'solution.py'))
    sol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sol)
    lib = C.CDLL(so_path)
    lib.mg_step.restype = None
    lib.mg_spread.restype = C.c_int
    lib.wlob_step.restype = None

    tags = tuple(t for t in ('a0', 'a', 'b') if ((t + '_dims') in z or (t + '_wdims') in z))
    for tag in tags:
        e = sol._SideEng(lib, z, tag)
        z['ref_' + tag] = np.stack([e.step(x).copy() for x in z['ref_x']]).astype(np.float32)
        lib.mg_q8_reset()
        lib.wlob_q8_reset()

    np.savez_compressed(os.path.join(args.outdir, 'weights.npz'), **z)
    ok = sol._selftest(lib, dict(np.load(os.path.join(args.outdir, 'weights.npz'))))
    assert ok, 'Self-test failed!'

    with zipfile.ZipFile(args.zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zout:
        for fn in ('solution.py', 'weights.npz', 'mgu16x.c', 'wlob_c.c', 'mgu16x_avx2.so'):
            zout.write(os.path.join(args.outdir, fn), arcname=fn)
    mb_sz = os.path.getsize(args.zip_path) / (1024 * 1024)
    print(f'BUILT {args.zip_path} ({mb_sz:.2f} MB) tags={tags} selftest={ok}')
    assert mb_sz < 20.0, f'Zip exceeds 20 MB limit: {mb_sz:.2f} MB'


if __name__ == '__main__':
    main()
