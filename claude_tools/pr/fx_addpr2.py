"""Add the state-dependent r3 readout AND the state router between r3 nets to an already repacked (fast kernel v2) package:
solution.py is replaced by solution_pr2.py, the classifier arrays pr_* and the router arrays pr_mw / pr_eps / pr_nk are added to weights.npz.
usage: fx_addpr2.py IN.zip OUT.zip PR.npz SOLUTION_PR2.py MW_TRAIN MW_VALID [NK]     MW_* = comma list of regime-3 pool weights of the nets of engine B, e.g. 0.45,0,0.55  0.45,0.55,0
The pool weights stored in the package (the fallback) must equal MW_VALID."""
import sys, os, zipfile, tempfile, shutil, hashlib, importlib.util
import numpy as np
src, dst, prf, solf, mwt, mwv = sys.argv[1:7]; nk = int(sys.argv[7]) if len(sys.argv) > 7 else None
D = tempfile.mkdtemp(prefix='addpr2_')
with zipfile.ZipFile(src) as zf: zf.extractall(D)
assert hashlib.md5(open(os.path.join(D, 'solution.py'), 'rb').read()).hexdigest() == '5293f0b40be5af22d6251b2c7df11f3b', 'input is not a v2 fast package'
z = dict(np.load(os.path.join(D, 'weights.npz'))); pr = dict(np.load(prf)); nb = len(z['b_wdims'])
for k, v in pr.items(): assert k.startswith('pr_') and k not in z; z[k] = v
mw = np.array([[float(v) for v in mwt.split(',')], [float(v) for v in mwv.split(',')]], np.float32); assert mw.shape == (2, nb), (mw.shape, nb)
for i in range(nb):
    assert abs(float(z['b_wf%d' % i][7]) - 0.68) < 1e-6, ('unexpected default readout', i, float(z['b_wf%d' % i][7]))
    assert abs(float(z['b_wf%d' % i][3]) - float(mw[1, i])) < 2e-6, ('package pool weight differs from MW_VALID', i, float(z['b_wf%d' % i][3]), float(mw[1, i]))
    # 11-15: the builder packs a net whose regime-3 pool weight is exactly 0 WITHOUT its regime-3 head (dead net: near-constant output).
    # Every net that some state uses must therefore be built with a non-zero weight (standby nets: 0.000001).
    assert not ((mw[0, i] > 0 or mw[1, i] > 0) and abs(float(z['b_wf%d' % i][3])) < 5e-7), ('net used by a state was built with pool weight 0: it is packed dead', i)
assert abs(float(mw[0].sum()) - 1.0) < 1e-6 and abs(float(mw[1].sum()) - 1.0) < 1e-6, mw
z['pr_mw'] = mw; z['pr_eps'] = np.array([1e-6], np.float32); z['pr_nk'] = np.array([nk if nk is not None else len(np.asarray(z['pr_n']).ravel())], np.int32)
np.savez(os.path.join(D, 'weights.npz'), **z); shutil.copyfile(solf, os.path.join(D, 'solution.py'))
spec = importlib.util.spec_from_file_location('sol_pr2', os.path.join(D, 'solution.py')); sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)
pm = sol.PredictionModel(); assert pm._pr is not None and pm._pr_mw is not None and len(pm._pr_def) == nb, 'state code not loaded'
with zipfile.ZipFile(dst, 'w', compression=zipfile.ZIP_DEFLATED) as zo:
    for f in ('solution.py', 'weights.npz', 'mgu16x.c', 'wlob5_c.c', 'mgu16x_avx2.so'): zo.write(os.path.join(D, f), f)
print('ADDPR2', os.path.basename(dst), '| stages', pm._pr['n'], '| readout train/valid', pm._pr['ro'], '| pool train', pm._pr_mw[0].tolist(), 'valid', pm._pr_mw[1].tolist(), '| net stages', pm._pr_nk,
      '| defaults', pm._pr_def, pm._pr_mwdef, '| size %.2f MB' % (os.path.getsize(dst) / 1e6))
shutil.rmtree(D, ignore_errors=True)
