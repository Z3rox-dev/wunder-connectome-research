"""Smoke report of a package run on V2 (run_pkg_v2 output SMK_NAME) against a reference run: finiteness, amplitude, zero rows, per-regime identity/correlation, in-sample scores.
usage: fx_smk.py NAME REF"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
n, ref = 'SMK_' + sys.argv[1], 'SMK_' + sys.argv[2]
A = np.load(PRED + n + '.npy', mmap_mode='r'); B = np.load(PRED + ref + '.npy', mmap_mode='r'); bad = 0; mx = 0.0; z = 0
for s in V2:
    p = np.asarray(A[s], np.float32); bad += int((~np.isfinite(p)).sum()); mx = max(mx, float(np.abs(p).max())); z += int((np.abs(p[WARM:]).max(1) == 0).sum())
print(n, 'non-finite values:', bad, ' max |prediction|:', round(mx, 3), ' rows >= 99 with both outputs exactly 0:', z)
for r in range(4):
    ii = V2[RV[V2] == r]; a = np.concatenate([np.asarray(A[s], np.float32)[WARM:].ravel() for s in ii[:80]]); b = np.concatenate([np.asarray(B[s], np.float32)[WARM:].ravel() for s in ii[:80]])
    print('r%d  %s vs %s: identical %s  corr %.5f  max diff %.4f  rms ratio %.4f' % (r, n, ref, bool(np.array_equal(a, b)), np.corrcoef(a, b)[0, 1], np.abs(a - b).max(), np.sqrt((a ** 2).mean() / (b ** 2).mean())))
M = moments([ref, n]); G = M.sum(1)
print('in-sample V2 (production nets saw V2: only a sanity level):  ' + '  '.join(f'{g} {corr(G[sel(rr)].sum(0), [1, 0]):.4f}->{corr(G[sel(rr)].sum(0), [0, 1]):.4f}' for g, rr in (('r0', 0), ('r1', 1), ('r2', 2), ('r3', 3), ('all', None))))
