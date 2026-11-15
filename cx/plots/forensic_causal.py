"""Non-causality test of the a-columns (centred smoothing / countdown leaks): explain x_t (non-sentinel rows) by its own lags + PAST event
indicators, then add FUTURE event indicators t+1..t+20; report out-of-sample (other sequences) R2 gain."""
import numpy as np, pyarrow.parquet as pq, sys
sys.path.insert(0, '/workspace/cx'); from plots.forensic_common import *
from concurrent.futures import ThreadPoolExecutor
rs = np.random.RandomState(2); ids = np.sort(np.concatenate([rs.choice(np.flatnonzero(REG == g), 6, replace=False) for g in range(4)]))
def rd(g):
    p = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); t = p.read_row_group(int(g))
    return np.column_stack([t.column(i).to_numpy() for i in range(4, 116)]).astype(np.float64)
with ThreadPoolExecutor(12) as ex: XS = list(ex.map(rd, ids))
K = 20
def design(x, c):
    T = len(x); ev = np.c_[x[:, 109] < -5, x[:, 110] < -5, x[:, 111] < -5, np.r_[False, (np.diff(x[:, 44:52], axis=0) != 0).any(1)], np.r_[False, (np.diff(x[:, 96:104], axis=0) != 0).any(1)]].astype(float)
    sh = lambda a, k: np.roll(a, k, 0)
    past = [sh(x[:, [c]], k) for k in range(1, 4)] + [sh(ev, k) for k in range(0, K + 1)] + [sh(x[:, 104:105], k) for k in range(0, 4)]
    fut = [sh(ev, -k) for k in range(1, K + 1)] + [sh(x[:, 104:105], -k) for k in range(1, 4)]
    ok = np.zeros(T, bool); ok[K + 5:T - K - 5] = True; ok &= x[:, c] > -5; ok &= np.roll(x[:, c], 1) > -5
    return np.c_[np.ones(T), np.hstack(past)][ok], np.hstack(fut)[ok], x[ok, c]
for c in range(104, 112):
    A = [design(x, c) for x in XS]; tr = range(0, 24, 2); te = range(1, 24, 2)
    def fit(use_f):
        Xtr = np.vstack([np.c_[A[i][0], A[i][1]] if use_f else A[i][0] for i in tr]); ytr = np.concatenate([A[i][2] for i in tr])
        b = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
        Xte = np.vstack([np.c_[A[i][0], A[i][1]] if use_f else A[i][0] for i in te]); yte = np.concatenate([A[i][2] for i in te])
        return 1 - ((yte - Xte @ b) ** 2).mean() / yte.var()
    r0, r1 = fit(False), fit(True)
    print(f'col {c} (a{c - 104}): OOS R2 past-only {r0:.4f}  + future events {r1:.4f}  gain {r1 - r0:+.4f}', flush=True)
