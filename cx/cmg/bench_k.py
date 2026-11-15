"""Parity + speed of the batched kernel mg_stepk (mgu16k) vs per-row mg_step on a routed package's weights, rows batched by the valid mask."""
import ctypes as C, sys, time
import numpy as np
NF = 112
pkg = sys.argv[1]; nseq = int(sys.argv[2]) if len(sys.argv) > 2 else 4; KB = 256
z = np.load(pkg + '/weights.npz')
lib = C.CDLL('/workspace/cx/cmg/mgu16k_avx2.so'); lib.mg_step.restype = None; lib.mg_stepk.restype = C.c_int
sys.path.insert(0, pkg); import importlib.util
spec = importlib.util.spec_from_file_location('sol', pkg + '/solution.py'); sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)
P = C.POINTER(C.c_float)
class EngK(sol._Eng):
    def __init__(s, lib, z, tag):
        super().__init__(lib, z, tag); s.X = np.zeros((KB, NF), np.float32); s.Xp = s.X.ctypes.data_as(P); s.g = lib.mg_stepk
    def stepk(s, X, head):
        k = len(X); s.X[:k] = X; r = s.g(s.nm, s.hp, s.Wfp, s.Whp, s.Sp, s.Xp, k, int(head), s.op); assert r == 0; return s.out
vx = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'); vm = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r')
for tag in ('a', 'b'):
    e1 = sol._Eng(lib, z, tag); e2 = EngK(lib, z, tag); t1 = t2 = 0.0; md = 0.0; nr = 0
    for q in range(nseq):
        X = np.asarray(vx[q], np.float32); m = np.asarray(vm[q]) > 0; m[:99] = False; nr += len(X)
        e1.reset(); o1 = []; t = time.perf_counter()
        for i in range(len(X)):
            y = e1.step(X[i])
            if m[i]: o1.append(y.copy())
        t1 += time.perf_counter() - t
        e2.reset(); o2 = []; t = time.perf_counter(); s0 = 0
        for i in np.flatnonzero(m):
            while i + 1 - s0 > KB: e2.stepk(X[s0:s0 + KB], False); s0 += KB
            o2.append(e2.stepk(X[s0:i + 1], True).copy()); s0 = i + 1
        t2 += time.perf_counter() - t
        md = max(md, np.abs(np.array(o1) - np.array(o2)).max())
    print(f'set {tag}: {e1.nm} models | per-row {1e6 * t1 / nr:.1f} us/row | batched {1e6 * t2 / nr:.1f} us/row | speedup {t1 / t2:.2f}x | max|diff| {md:.2e}')
