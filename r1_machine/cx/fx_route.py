"""Regime routing check of a built package: decision of the package's own router (first 99 rows of the sequence) against the true tick-unit regime, on all valid sequences and on 2000 train sequences.
usage: fx_route.py PKGDIR"""
import numpy as np, sys, os, importlib.util
os.environ.setdefault('OMP_NUM_THREADS', '1')
pkg = sys.argv[1]; spec = importlib.util.spec_from_file_location('sol', os.path.join(pkg, 'solution.py')); sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)
pm = sol.PredictionModel(); D = '/workspace/cx/data/'; UN = np.array([.125, .241, .469, .657])
def reg_of(x99):
    pm._start(); pm._wbuf[:99] = x99; pm.n = 99
    if pm._decide_fn is not None: return int(pm._decide_fn(pm._wbufp, pm.n, pm._mup, pm._sdp, pm._cwp, pm._cbp, pm._rt_wqp, pm._rt_VAp))
    eng = pm._decide(); return {id(pm.B): 3}.get(id(eng), -1)
for tag, n in (('valid', None), ('train', 2000)):
    X = np.load(D + f'{tag}_x.npy', mmap_mode='r'); R = np.argmin(np.abs(np.load(D + f'{tag}_unit.npy')[:, None] - UN[None]), 1)
    ii = np.arange(len(R)) if n is None else np.sort(np.random.RandomState(1).choice(len(R), n, replace=False))
    dec = np.array([reg_of(np.asarray(X[i, :99], np.float32)) for i in ii]); ok = dec == R[ii]
    print(f'{tag}: {len(ii)} sequences, routed to the true regime: {int(ok.sum())} ({ok.mean() * 100:.2f} %)   confusion (true -> routed): ' + str({(int(a), int(b)): int(((R[ii] == a) & (dec == b)).sum()) for a in range(4) for b in range(4) if a != b and ((R[ii] == a) & (dec == b)).any()}), flush=True)
