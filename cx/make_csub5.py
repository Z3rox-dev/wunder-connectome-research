"""Like make_csub4.py but with the mgu16h kernel (adds the hierarchical side->instrument encoder) and the lean predict(): shipped AVX2/F16C .so -> runtime gcc build -> single-model ONNX.
usage: python make_csub.py <out_dir> <fallback_onnx_dir> <ckpt> [<ckpt> ...]"""
import sys, os, shutil, zipfile, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/cx/cmg')
from common import Net
from pack import pack16h, CMinGRU16H

SOL = r'''"""Alfa Connectome submission: average of several streaming minGRU networks, evaluated row by row by a small C kernel
(AVX2/F16C, half-precision weights; unmixed volume-block features computed in C) through ctypes. Falls back to a runtime-compiled
build and finally to a single-model ONNX graph; every C engine is self-tested against stored reference outputs before use."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import ctypes as C, subprocess, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
NF = 112


def _flags():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("flags"):
                return set(line.split(":", 1)[1].split())
    except Exception:
        pass
    return set()


class _CEngine:
    def __init__(self, so, z, half):
        self.lib = C.CDLL(str(so)); self.lib.mg_step.restype = None; self.half = half
        dims = z["dims"].astype(np.int32); self.nm = len(dims); self.dims = dims
        self.hdr = np.ascontiguousarray(dims.ravel()); P = C.POINTER(C.c_float); PH = C.POINTER(C.c_uint16)
        self.S = [np.zeros(NF + 1 + 44 + int(h[2] * h[1]) + 2 * NF + 176 + 6 * int(max(h[0], h[1])) + 2 * int(h[3]) + max(2 * int(h[5]) + 16, 4 * int(h[7]) + 48, 6 * int(h[7]) + 16 + 2 * int(h[8]) + 16) + (int(h[0]) + 400) + 32, np.float32) for h in dims]
        self.Sp = (P * self.nm)(*[s.ctypes.data_as(P) for s in self.S]); self.hp = self.hdr.ctypes.data_as(C.POINTER(C.c_int))
        self.out = np.zeros(2, np.float32); self.op = self.out.ctypes.data_as(P); self.xb = np.zeros(NF, np.float32); self.xp = self.xb.ctypes.data_as(P)
        if half:
            self.Wf = [np.ascontiguousarray(z[f"f{i}"]) for i in range(self.nm)]; self.Wh = [np.ascontiguousarray(z[f"h{i}"]) for i in range(self.nm)]
            self.Wfp = (P * self.nm)(*[w.ctypes.data_as(P) for w in self.Wf]); self.Whp = (PH * self.nm)(*[w.ctypes.data_as(PH) for w in self.Wh])
            self.args = (self.nm, self.hp, self.Wfp, self.Whp, self.Sp, self.xp, self.op)
        else:
            self.W = [np.ascontiguousarray(z[f"p{i}"]) for i in range(self.nm)]; self.Wp = (P * self.nm)(*[w.ctypes.data_as(P) for w in self.W])
            self.args = (self.nm, self.hp, self.Wp, self.Sp, self.xp, self.op)
        self.f = self.lib.mg_step; self.reset()

    def reset(self):
        for s in self.S:
            s[:] = 0.0; s[NF] = 1.0

    def step(self, x):
        self.xb[:] = x; self.f(*self.args); return self.out


class _OnnxEngine:
    def __init__(self):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL; so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.s = ort.InferenceSession(str(HERE / "model.onnx"), so, providers=["CPUExecutionProvider"])
        self.hn = [i.name for i in self.s.get_inputs()][2:]; self.on = [o.name for o in self.s.get_outputs()]
        self.shapes = [tuple(i.shape) for i in self.s.get_inputs()][2:]; self.reset()

    def reset(self):
        self.prev = None; self.h = [np.zeros(s, np.float32) for s in self.shapes]

    def step(self, x):
        x = x.reshape(1, -1)
        if self.prev is None:
            self.prev = x.copy()
        feed = {"x": x, "prev": self.prev}
        for n, h in zip(self.hn, self.h):
            feed[n] = h
        out = self.s.run(self.on, feed); self.h = out[1:]; self.prev = x.copy(); return out[0][0]


def _selftest(eng, z):
    try:
        eng.reset(); xs = z["ref_x"]; ys = z["ref_y"]
        out = np.stack([eng.step(x).copy() for x in xs]); eng.reset()
        return bool(np.isfinite(out).all() and np.abs(out - ys).max() < 5e-3)
    except Exception:
        return False


def _build(src, flags, tmp):
    so = Path(tmp) / (Path(src).stem + ".so")
    r = subprocess.run(["gcc", "-O3", *flags, "-ffast-math", "-shared", "-fPIC", "-o", str(so), str(src), "-lm"], capture_output=True, timeout=120)
    return so if r.returncode == 0 and so.exists() else None


class PredictionModel:
    def __init__(self):
        z = np.load(HERE / "weights.npz"); fl = _flags(); self.eng = None; self.kind = "onnx"
        self._tmp = tempfile.mkdtemp(prefix="mg_")
        cands = []
        if {"avx2", "fma", "f16c"} <= fl:
            cands += [("shipped-avx2", lambda: HERE / "mgu16h_avx2.so", True), ("gcc-avx2", lambda: _build(HERE / "mgu16h.c", ["-mavx2", "-mfma", "-mf16c"], self._tmp), True)]
        for name, get, half in cands:
            try:
                so = get()
                if so is None:
                    continue
                eng = _CEngine(so, z, half)
                if _selftest(eng, z if half else {"ref_x": z["ref_x"], "ref_y": z["ref_y32"]}):
                    self.eng = eng; self.kind = name; break
            except Exception:
                continue
        if self.eng is None:
            self.eng = _OnnxEngine()
        self.seq = None

        self.fast = isinstance(self.eng, _CEngine)
        if self.fast:
            self._xb = self.eng.xb; self._f = self.eng.f; self._args = self.eng.args; self._out = self.eng.out

    def predict(self, data_point):
        if data_point.seq_ix != self.seq:
            self.seq = data_point.seq_ix; self.eng.reset()
        if self.fast:                      # C engine: output already finite and clipped to [-2, 2] inside the kernel
            self._xb[:] = data_point.state
            self._f(*self._args)
            return self._out.copy() if data_point.need_prediction else None
        x = np.asarray(data_point.state, dtype=np.float32).reshape(-1)
        y = self.eng.step(x)
        if not data_point.need_prediction:
            return None
        y = np.asarray(y, dtype=np.float32).reshape(2).copy()
        if not (np.isfinite(y).all() and np.abs(y).max() <= 2.0):
            y = np.clip(np.nan_to_num(y, nan=0.0, posinf=2.0, neginf=-2.0), -2.0, 2.0)
        return y
'''

if __name__ == '__main__':
    out, fb, cks = sys.argv[1], sys.argv[2], sys.argv[3:]; os.makedirs(out, exist_ok=True)
    P16 = [pack16h(c) for c in cks]
    VX = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'); xs = np.asarray(VX[11][:400], dtype=np.float32)
    refs = []
    for c in cks:
        ck = torch.load(c, weights_only=False, map_location='cpu'); m = Net(ck['dscale'], **ck['cfg']); m.load_state_dict(ck['sd']); m.eval()
        with torch.no_grad(): refs.append(m(torch.from_numpy(xs[None]))[0][0, :, :2].numpy())
    cm = CMinGRU16H('/workspace/cx/cmg/mgu16h_avx2.so', P16); ref16 = np.stack([cm.step(x).copy() for x in xs])
    print('kernel vs torch mean on ref seq:', np.abs(ref16 - np.mean(refs, 0)).max())
    d = {'dims': np.array([h for _, h in P16], np.int32), 'ref_x': xs, 'ref_y': ref16.astype(np.float32)}
    for i, ((wf, wh), _) in enumerate(P16): d[f'f{i}'] = wf; d[f'h{i}'] = wh.view(np.uint16)
    np.savez(os.path.join(out, 'weights.npz'), **d)
    for f in ('mgu16h_avx2.so', 'mgu16h.c'): shutil.copy(f'/workspace/cx/cmg/{f}', os.path.join(out, f))
    shutil.copy(os.path.join(fb, 'model.onnx'), os.path.join(out, 'model.onnx'))
    open(os.path.join(out, 'solution.py'), 'w').write(SOL)
    with zipfile.ZipFile(out.rstrip('/') + '.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in ('solution.py', 'weights.npz', 'mgu16h_avx2.so', 'mgu16h.c', 'model.onnx'): zf.write(os.path.join(out, f), f)
    print('zip MB', round(os.path.getsize(out.rstrip('/') + '.zip') / 1e6, 2))
