import ctypes as C, sys, time, numpy as np
NF=112; pkg=sys.argv[1]; so=sys.argv[2]; KB=256
z=np.load(pkg+'/weights.npz'); lib=C.CDLL(so); lib.mg_stepk.restype=C.c_int
import importlib.util
spec=importlib.util.spec_from_file_location('sol',pkg+'/solution.py'); sol=importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)
P=C.POINTER(C.c_float); e=sol._Eng(lib,z,'b'); X=np.random.randn(KB,NF).astype(np.float32)*0.5; Xp=X.ctypes.data_as(P)
e.reset(); n=40; t=time.perf_counter()
for _ in range(n): lib.mg_stepk(e.nm,e.hp,e.Wfp,e.Whp,e.Sp,Xp,KB,1,e.op)
print(so.split('/')[-1], f'{1e6*(time.perf_counter()-t)/(n*KB)/e.nm:.2f} us per model-row (k={KB})')
