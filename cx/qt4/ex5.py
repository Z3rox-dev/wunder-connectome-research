"""Additivity test: rows where neither a5 nor a6 resets and both stay in their bins: G5' dp5 = G6' dp6  ->  log dp5 - log dp6 = l6[j] - l5[k] (two-way, bins only).
Exact (residual ~1e-6) => both are cumulative sums of the same dt in raw units.  Also test the shared-map hypothesis l5 = l6."""
import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); R = int(sys.argv[1]); NS = int(sys.argv[2])
Y = []; K5 = []; K6 = []
for s in np.flatnonzero(rv == R)[:NS]:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[109], FEATURE_COLUMNS[110]]); z5 = t[FEATURE_COLUMNS[109]].to_numpy().astype(np.float64); z6 = t[FEATURE_COLUMNS[110]].to_numpy().astype(np.float64)
    p5 = ndtr(z5) * 99; p6 = ndtr(z6) * 99; k5 = np.floor(p5).astype(int); k6 = np.floor(p6).astype(int); d5 = np.diff(p5); d6 = np.diff(p6)
    ok = (k5[1:] == k5[:-1]) & (k6[1:] == k6[:-1]) & (d5 > 1e-9) & (d6 > 1e-9) & (z5[:-1] > -5.19) & (z6[:-1] > -5.19)
    i = np.flatnonzero(ok); Y.append(np.log(d5[i]) - np.log(d6[i])); K5.append(k5[i + 1]); K6.append(k6[i + 1])
Y = np.concatenate(Y); K5 = np.concatenate(K5); K6 = np.concatenate(K6); n = len(Y)
M = coo_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[np.arange(n), np.arange(n)], np.r_[K6, 100 + K5])), shape=(n, 200)).tocsr()
sol = lsqr(M, Y, atol=1e-14, btol=1e-14, iter_lim=20000)[0]; res = Y - M @ sol
print(f'R{R}: rows {n}; residual |r| quantiles 50/90/99/99.9%: {np.quantile(np.abs(res), [.5, .9, .99, .999])}')
l6 = sol[:100]; l5 = sol[100:]; both = np.intersect1d(np.unique(K5), np.unique(K6)); off = np.median(l6[both] - l5[both])
print('shared-map check (l6 - l5 - median offset) on common bins:', np.round((l6[both] - l5[both] - off), 5))
np.savez(f'ex5_r{R}.npz', l5=l5, l6=l6, k5=np.unique(K5), k6=np.unique(K6))
