"""Log-EMA test: if a2 = QT(log E), E_t = lam E_{t-1} + (1-lam) dt_t and a4 = QT(log(dt_t / E_{t-1})), then for rows with a2 at t-1 and t in the same bin k, dp2 is a function of (a4_t, k) only.
Also the same for a3 with a4 (should FAIL if a3 is a different EMA)."""
import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); R = int(sys.argv[1]); NS = int(sys.argv[2])
for J in (2, 3):
    rows = []
    for s in np.flatnonzero(rv == R)[:NS]:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in (104, 104 + J, 108)]); a0 = t[FEATURE_COLUMNS[104]].to_numpy(); zj = t[FEATURE_COLUMNS[104 + J]].to_numpy().astype(np.float64); a4 = t[FEATURE_COLUMNS[108]].to_numpy()
        P = ndtr(zj) * 99; k = np.floor(P).astype(int); same = (k[1:] == k[:-1]); i = np.flatnonzero(same) + 1
        rows.append(np.c_[a4[i], k[i], P[i] - P[i - 1], a0[i]])
    X = np.concatenate(rows)
    for nm, key in (('(a4, bin)', X[:, [0, 1]]), ('(a0, bin)', X[:, [3, 1]])):
        o = np.lexsort(key.T[::-1]); ks = key[o]; ts = X[o, 2]; brk = np.r_[True, (ks[1:] != ks[:-1]).any(1)]; gid = np.cumsum(brk) - 1
        mn = np.full(gid[-1] + 1, np.inf); mx = np.full(gid[-1] + 1, -np.inf); np.minimum.at(mn, gid, ts); np.maximum.at(mx, gid, ts); sz = np.bincount(gid); m = sz >= 2
        rel = (mx - mn) / np.maximum(np.abs(mx) + np.abs(mn), 1e-12)
        print(f'a{J} R{R}: dp | {nm}: groups>=2 {m.sum()} | groups with relative range < 1e-4: {(rel[m] < 1e-4).mean():.4f}, < 1e-3: {(rel[m] < 1e-3).mean():.4f} | median rel range {np.median(rel[m]):.2e}', flush=True)
