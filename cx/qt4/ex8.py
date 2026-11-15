"""a1 / a4 formulas with decoded dt (rows where dt is resolved exactly).  a1 = f(ratio dt_t/dt_{t-1}) or f(difference)?  Determinism by grouping on the candidate raw value."""
import numpy as np, sys, pyarrow.parquet as pq
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); R = int(sys.argv[1]); NS = int(sys.argv[2])
M = np.load(f'dt_map_r{R}.npz'); zk = M['z']; dtk = M['dt']; okk = M['resolved']
def dec(a0):
    i = np.searchsorted(zk, a0); i = np.clip(i, 0, len(zk) - 1); hit = zk[i] == a0; return np.where(hit & okk[i], np.round(dtk[i]), np.nan)
X = []
for s in np.flatnonzero(rv == R)[:NS]:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(104, 112)]); E = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(104, 112)])
    dt = dec(E[:, 0]); X.append(np.c_[dt[1:], dt[:-1], E[1:, 1], E[1:, 4], E[:-1, 2]])
X = np.concatenate(X); X = X[np.isfinite(X[:, 0]) & np.isfinite(X[:, 1])]; print('rows with both dt resolved', len(X))
def det(key, tv, nm):
    o = np.lexsort(key.T[::-1]); ks = key[o]; ts = tv[o]; brk = np.r_[True, (ks[1:] != ks[:-1]).any(1)]; gid = np.cumsum(brk) - 1
    mn = np.full(gid[-1] + 1, np.inf); mx = np.full(gid[-1] + 1, -np.inf); np.minimum.at(mn, gid, ts); np.maximum.at(mx, gid, ts); sz = np.bincount(gid); m = sz >= 2; d = (mx - mn) < 1e-6
    print(f'  {nm}: groups>=2 {m.sum()}, deterministic {d[m].mean():.4f}, monotone in key: Spearman', end=' ')
    from scipy.stats import spearmanr; print(f'{spearmanr(key[:, 0], tv)[0]:.6f}')
r = np.round(np.log(X[:, 0]) - np.log(X[:, 1]), 12); df = X[:, 0] - X[:, 1]
det(r[:, None], X[:, 2], 'a1 | log ratio'); det(df[:, None], X[:, 2], 'a1 | difference'); det(np.round(X[:, 0] / X[:, 1], 12)[:, None], X[:, 2], 'a1 | ratio')
# example: equal ratios, different scales
for a, b in ((2, 1), (4, 2), (8, 4), (6, 3), (10, 5), (20, 10)):
    m = (X[:, 0] == a * 1.0) & (X[:, 1] == b * 1.0) if R != 99 else None
    if m.any(): print(f'   dt_t={a}, dt_t-1={b}: a1 values {np.unique(X[m, 2])[:4]}')
