"""EMA test for a2/a3: within one bin k of the map (rows t-1 and t in the same bin):  dp = alpha_k * x_t - (1-lam) * (p_{t-1} - k) + beta_k   with x = dt or log dt (or 1/dt).
Fit per x-type with bin-specific alpha_k, beta_k and a COMMON (1-lam); report residual and lambda (also the half-life in rows)."""
import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
from scipy.sparse import coo_matrix, hstack
from scipy.sparse.linalg import lsqr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); R = int(sys.argv[1]); NS = int(sys.argv[2])
M = np.load(f'dt_map_r{R}.npz'); zk = M['z']; dtk = M['dt']; okk = M['resolved']
def dec(a0):
    i = np.clip(np.searchsorted(zk, a0), 0, len(zk) - 1); hit = zk[i] == a0; return np.where(hit & okk[i], np.round(dtk[i]), np.nan), np.where(hit, dtk[i], np.nan)
for J in (2, 3):
    rows = []
    for s in np.flatnonzero(rv == R)[:NS]:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[104], FEATURE_COLUMNS[104 + J]]); a0 = t[FEATURE_COLUMNS[104]].to_numpy(); zj = t[FEATURE_COLUMNS[104 + J]].to_numpy().astype(np.float64)
        dte, dta = dec(a0); P = ndtr(zj) * 99; k = np.floor(P).astype(int); same = (k[1:] == k[:-1]) & (k[1:] >= 1) & (k[1:] <= 97)
        i = np.flatnonzero(same) + 1; rows.append(np.c_[P[i] - P[i - 1], P[i - 1] - k[i], k[i], dta[i], dte[i]])
    X = np.concatenate(rows); X = X[np.isfinite(X[:, 3])]; n = len(X); kb = X[:, 2].astype(int); ub, ib = np.unique(kb, return_inverse=True); nb = len(ub)
    for nm, x in (('dt', X[:, 3]), ('log dt', np.log(X[:, 3])), ('1/dt', 1 / X[:, 3]), ('sqrt dt', np.sqrt(X[:, 3]))):
        A1 = coo_matrix((x, (np.arange(n), ib)), shape=(n, nb)); A2 = coo_matrix((np.ones(n), (np.arange(n), ib)), shape=(n, nb)); A3 = coo_matrix(X[:, 1:2])
        Mx = hstack([A1, A2, A3]).tocsr(); sol = lsqr(Mx, X[:, 0], atol=1e-14, btol=1e-14, iter_lim=20000)[0]; res = X[:, 0] - Mx @ sol; lam = 1 + sol[-1]
        print(f'a{J} R{R} x={nm:7s}: rows {n}, bins {nb} | residual rms {np.sqrt(np.mean(res ** 2)):.3e} (|res| 99% {np.quantile(np.abs(res), .99):.2e}, dp rms {np.sqrt(np.mean(X[:, 0] ** 2)):.2e}) | 1-lam {-sol[-1]:.6f} lam {lam:.6f} half-life {np.log(.5) / np.log(lam) if 0 < lam < 1 else np.nan:.2f} rows', flush=True)
