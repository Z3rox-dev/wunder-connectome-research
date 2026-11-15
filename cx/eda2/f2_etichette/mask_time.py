"""Is the scoring mask a time sampler? P(scored) vs a0 (log time increment) deciles and vs time since previous scored row; label weight share by class."""
import numpy as np, pyarrow.parquet as pq
f = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); U = np.load('/workspace/cx/data/valid_unit.npy')
for u in (0.657, 0.469, 0.241, 0.125):
    ids = np.flatnonzero(np.abs(U - u) < .01)[:30]; A0 = []; M = []; GAP = []; Y = []; DT=[]
    for g in ids:
        t = f.read_row_group(g, columns=['a0', 'is_scored', 't0', 't1']).to_pandas()
        a0 = t.a0.values.astype(float); m = t.is_scored.values; dt = np.exp(3 * a0); tm = np.cumsum(dt)
        A0.append(a0[99:]); M.append(m[99:]); Y.append(np.round(t[['t0', 't1']].values[99:] / u).astype(int))
        sc = np.flatnonzero(m); GAP.append(np.diff(tm[sc]) / np.median(dt)); DT.append(dt[99:]/np.median(dt))
    A0, M, Y, DT = map(np.concatenate, (A0, M, Y, DT)); GAP = np.concatenate(GAP)
    q = np.quantile(A0, np.linspace(0, 1, 11)); k = np.clip(np.digitize(A0, q) - 1, 0, 9)
    print(f'unit {u}: P(scored) by a0 decile', np.round([M[k == i].mean() for i in range(10)], 3))
    print(f'   share of total time on scored rows {DT[M].sum()/DT.sum():.3f} vs share of rows {M.mean():.3f}; gap between scored rows (median-row time units) quantiles 10/50/90/99', np.round(np.percentile(GAP, [10, 50, 90, 99]), 1), 'CV', round(GAP.std()/GAP.mean(), 2))
    run = Y.max(1) > 0; w = np.abs(np.clip(Y * u, -2, 2)).sum(1)
    print(f'   scored: run rows {run[M].mean():.3f} of rows, {w[M & run].sum()/w[M].sum():.3f} of |y| weight; unscored run rows {run[~M].mean():.3f}')
