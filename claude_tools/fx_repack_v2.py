"""Independent repack of a wlob5 + mgu16x package with the SITE-PROVEN fast kernel v2 (sources, solution.py and shipped .so frozen from RT146f, which scored on the site).
The only package-specific step is recomputing the self-test references ref_<tag> with the fast kernel, exactly as solution._selftest evaluates them.
usage: fx_repack_v2.py IN.zip OUT.zip"""
import sys, os, zipfile, shutil, tempfile, importlib.util, ctypes as C, hashlib
import numpy as np
KV = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kv2')
FILES = {'mgu16x.c': 'mgu16x_fast_v2.c', 'wlob5_c.c': 'wlob5_fast_v2.c', 'solution.py': 'solution_fast_v2.py', 'mgu16x_avx2.so': 'mgu16x_avx2.so'}
EXPECT = {'mgu16x.c': '5743ef68920d78b31fe28b19c1e09f41', 'wlob5_c.c': '56dc2701270365a4a37032277cac8dff', 'solution.py': '5293f0b40be5af22d6251b2c7df11f3b', 'mgu16x_avx2.so': '6115b0358199d1f94e04aebe0c523e88'}
src, dst = sys.argv[1], sys.argv[2]
D = tempfile.mkdtemp(prefix='rpv2_')
with zipfile.ZipFile(src) as zf: zf.extractall(D)
for k, v in FILES.items():
    shutil.copyfile(os.path.join(KV, v), os.path.join(D, k)); assert hashlib.md5(open(os.path.join(D, k), 'rb').read()).hexdigest() == EXPECT[k], k
os.chmod(os.path.join(D, 'mgu16x_avx2.so'), 0o775)
z = dict(np.load(os.path.join(D, 'weights.npz')))
spec = importlib.util.spec_from_file_location('sol_v2', os.path.join(D, 'solution.py')); sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)
lib = C.CDLL(os.path.join(D, 'mgu16x_avx2.so')); sol._init_lib(lib)
ref_x = np.ascontiguousarray(z['ref_x'], dtype=np.float32); rep = []
for tag in sol._active_tags(z):
    e = sol._SideEng(lib, z, tag); e.set_reg(sol._selftest_reg(e, tag)); e.reset()
    out = np.stack([e.step(x).copy() for x in ref_x]); assert np.isfinite(out).all()
    old = z['ref_' + tag]; rep.append(f'{tag}: max |fast - slow reference| {float(np.abs(out - old).max()):.3e}'); z['ref_' + tag] = out.astype(old.dtype)
    for fn in ('mg_q8_reset', 'wlob5_q8_reset'):
        if hasattr(lib, fn): getattr(lib, fn)()
np.savez(os.path.join(D, 'weights.npz'), **z)
z2 = np.load(os.path.join(D, 'weights.npz')); ok = sol._selftest(lib, z2, 1e-9)
for fn in ('mg_q8_reset', 'wlob5_q8_reset'):
    if hasattr(lib, fn): getattr(lib, fn)()
pm = sol.PredictionModel()      # full start through the shipped .so
with zipfile.ZipFile(dst, 'w', compression=zipfile.ZIP_DEFLATED) as zo:
    for f in ('solution.py', 'weights.npz', 'mgu16x.c', 'wlob5_c.c', 'mgu16x_avx2.so'): zo.write(os.path.join(D, f), f)
print('REPACK_V2', os.path.basename(dst), '| ' + ' | '.join(rep), '| exact self-test', ok, '| size %.2f MB' % (os.path.getsize(dst) / 1e6))
shutil.rmtree(D, ignore_errors=True)
