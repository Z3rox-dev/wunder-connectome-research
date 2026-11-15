"""Add the state-dependent r3 readout to an already repacked (fast kernel v2) package: solution.py is replaced by solution_pr.py and the classifier arrays pr_* are added to weights.npz.
usage: fx_addpr.py IN.zip OUT.zip PR.npz SOLUTION_PR.py"""
import sys, os, zipfile, tempfile, shutil, hashlib, importlib.util
import numpy as np
src, dst, prf, solf = sys.argv[1:5]
D = tempfile.mkdtemp(prefix='addpr_')
with zipfile.ZipFile(src) as zf: zf.extractall(D)
assert hashlib.md5(open(os.path.join(D, 'solution.py'), 'rb').read()).hexdigest() == '5293f0b40be5af22d6251b2c7df11f3b', 'input is not a v2 fast package'
z = dict(np.load(os.path.join(D, 'weights.npz'))); pr = dict(np.load(prf))
for k, v in pr.items(): assert k.startswith('pr_') and k not in z; z[k] = v
for i in range(len(z['b_wdims'])): assert abs(float(z['b_wf%d' % i][7]) - 0.68) < 1e-6, ('unexpected default readout', i, float(z['b_wf%d' % i][7]))
np.savez(os.path.join(D, 'weights.npz'), **z); shutil.copyfile(solf, os.path.join(D, 'solution.py'))
spec = importlib.util.spec_from_file_location('sol_pr', os.path.join(D, 'solution.py')); sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)
pm = sol.PredictionModel(); assert pm._pr is not None and len(pm._pr_def) == len(z['b_wdims']), 'classifier not loaded'
with zipfile.ZipFile(dst, 'w', compression=zipfile.ZIP_DEFLATED) as zo:
    for f in ('solution.py', 'weights.npz', 'mgu16x.c', 'wlob5_c.c', 'mgu16x_avx2.so'): zo.write(os.path.join(D, f), f)
print('ADDPR', os.path.basename(dst), '| stages', pm._pr['n'], '| readout train/valid', pm._pr['ro'], '| default', pm._pr_def, '| size %.2f MB' % (os.path.getsize(dst) / 1e6))
shutil.rmtree(D, ignore_errors=True)
