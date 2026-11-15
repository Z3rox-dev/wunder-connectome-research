"""Determinism tests for the extras: is target column T a function of the key columns K (rows grouped by exact float32 values of K)?
Report share of groups (size>=2) whose T range < 1e-6, and share of rows in such groups.  Columns: a0..a7 at row t ('a0') or t-1 ('a0-')."""
import numpy as np, sys, pyarrow.parquet as pq, collections
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); R = int(sys.argv[1]); NS = int(sys.argv[2])
X = []
for s in np.flatnonzero(rv == R)[:NS]:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(104, 112)]); E = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(104, 112)])
    X.append(np.c_[E[1:], E[:-1]])      # 0..7 = a_j(t), 8..15 = a_j(t-1)
X = np.concatenate(X)
def col(nm): return X[:, int(nm[1]) + (8 if nm.endswith('-') else 0)]
TESTS = [('a1', ['a0', 'a0-']), ('a1', ['a0']), ('a2', ['a2-', 'a0']), ('a3', ['a3-', 'a0']), ('a2', ['a2-', 'a0', 'a0-']), ('a4', ['a0', 'a0-']), ('a4', ['a0', 'a2-']), ('a4', ['a0', 'a3-']), ('a4', ['a0', 'a2']), ('a4', ['a0', 'a3']), ('a4', ['a1', 'a0']),
         ('a3', ['a2', 'a2-', 'a3-']), ('a5', ['a5-', 'a0']), ('a6', ['a6-', 'a0'])]
for T, K in TESTS:
    key = np.stack([col(k) for k in K], 1); tv = col(T)
    o = np.lexsort(key.T[::-1]); ks = key[o]; ts = tv[o]; brk = np.r_[True, (ks[1:] != ks[:-1]).any(1)]; gid = np.cumsum(brk) - 1
    mn = np.full(gid[-1] + 1, np.inf); mx = np.full(gid[-1] + 1, -np.inf); np.minimum.at(mn, gid, ts); np.maximum.at(mx, gid, ts); sz = np.bincount(gid)
    m = sz >= 2; det = (mx - mn) < 1e-6
    print(f'R{R} {T} | {K}: groups>=2 {m.sum()} ({sz[m].sum() / len(ts):.3f} of rows) | deterministic groups {det[m].mean():.4f} (rows {sz[m & det].sum() / sz[m].sum():.4f}) | median range of non-det groups {np.median((mx - mn)[m & ~det]) if (m & ~det).any() else 0:.2e}', flush=True)
