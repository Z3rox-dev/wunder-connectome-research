"""Hypothesis: a5/a6 raw = sum of dt since reset, dt = h(a0 value).  Within one quantile bin k of a5: dP = dt / w_k  ->  log dP = log dt(a0) - log w_k.
Two-way additive fit (a0-value effect + bin effect) on rows where a5 stays in the same bin and does not reset; report residual spread."""
import numpy as np, sys, pyarrow.parquet as pq, collections
from scipy.special import ndtr
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
R = int(sys.argv[1]); NS = int(sys.argv[2]); J = int(sys.argv[3]); LAG = int(sys.argv[4]) if len(sys.argv) > 4 else 0   # J = 5 or 6; LAG: a0 of row t-LAG
A0 = []; LD = []; BK = []
for s in np.flatnonzero(rv == R)[:NS]:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[104], FEATURE_COLUMNS[104 + J]]); a0 = t[FEATURE_COLUMNS[104]].to_numpy(); zj = t[FEATURE_COLUMNS[104 + J]].to_numpy().astype(np.float64)
    P = ndtr(zj) * 99; k = np.floor(P).astype(int); d = P[1:] - P[:-1]
    ok = (k[1:] == k[:-1]) & (d > 1e-9) & (zj[:-1] > -5.19) & (zj[1:] > -5.19)
    idx = np.flatnonzero(ok) + 1
    A0.append(a0[idx - LAG]); LD.append(np.log(d[idx - 1])); BK.append(k[idx])
A0 = np.concatenate(A0); LD = np.concatenate(LD); BK = np.concatenate(BK)
ua, ia = np.unique(A0, return_inverse=True); ub, ib = np.unique(BK, return_inverse=True); n = len(LD)
M = coo_matrix((np.ones(2 * n), (np.r_[np.arange(n), np.arange(n)], np.r_[ia, len(ua) + ib])), shape=(n, len(ua) + len(ub))).tocsr()
sol = lsqr(M, LD, atol=1e-12, btol=1e-12, iter_lim=5000)[0]; res = LD - M @ sol
print(f'R{R} a{J} lag{LAG}: rows {n}, distinct a0 {len(ua)}, bins {len(ub)}; residual |r| quantiles 50/90/99/99.9%: {np.quantile(np.abs(res), [.5, .9, .99, .999])}')
# relative dt per a0 value (exp of effect), normalised so that the most common a0 value -> 1
cnt = np.bincount(ia); e = sol[:len(ua)]; ref = e[cnt.argmax()]; rel = np.exp(e - ref)
o = np.argsort(ua); print('a0 value -> relative dt (count) for the 25 most common:')
for i in np.argsort(-cnt)[:25]: print(f'   a0 {ua[i]: .4f}  dt {rel[i]:10.5f}  n {cnt[i]}')
np.savez(f'ex2_r{R}_a{J}_lag{LAG}.npz', ua=ua, rel=rel, cnt=cnt, ub=ub, binlog=sol[len(ua):])
