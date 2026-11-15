"""dp half: joint linear fit  G(P_j) = B_j . (1, d1, d1_prev, dask, dbid)  on no-trade rows; unknowns: monotone knots of the regime map (q0 = 0) and B (4 x 5), gauge B[3, d1] = 1.
usage: dp1.py REGIME NSEQ"""
import numpy as np, sys, torch, pyarrow.parquet as pq, collections
from scipy.special import ndtr
from scipy.optimize import lsq_linear
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
R = int(sys.argv[1]); NS = int(sys.argv[2]); np.set_printoptions(linewidth=250, precision=4, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
qp = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); PQ = qp['q'].numpy()[R]; PA0 = (qp['A0'] / qp['nw']).numpy(); KN = np.arange(100.0); T = {}
for s in np.flatnonzero(rv == R)[:NS]:
    for lo in (0, 52):
        cols = list(range(lo, lo + 11)) + list(range(lo + 44, lo + 52)); t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols]).astype(np.float64)
        mb = np.round(np.interp(ndtr(z[:, :11]) * 99, KN, PQ) @ PA0.T); e = mb[:, 0]; d1 = -mb[:, 1]; dd = np.diff(d1, prepend=d1[0]); P = ndtr(z[:, 11:15]) * 99; dv = z[:, 15:19]
        rest = np.abs(dv - np.median(dv, 0)).max(1) < 1e-9; nt = rest & np.roll(rest, 1); nt[0] = False; key = np.stack([d1, e + dd, e - dd], 1)[nt]; Pn = np.round(P[nt], 6)
        for k, p in zip(map(tuple, key), map(tuple, Pn)):
            if k not in T: T[k] = [p, 0]
            T[k][1] += 1
K = np.array(list(T.keys())); PP = np.array([v[0] for v in T.values()]); cnt = np.array([v[1] for v in T.values()]); ok = (PP.min(1) > 1e-6) & (PP.max(1) < 99 - 1e-6); K, PP, cnt = K[ok], PP[ok], cnt[ok]; n = len(K); print(f'r{R}: distinct no-trade states {n} (rows {cnt.sum()})')
C = np.concatenate([np.ones((n, 1)), K], 1); W = np.sqrt(np.minimum(cnt, 500.0)); rows = []; rhs = []
for j in range(4):
    X = np.zeros((n, 99 + 16)); X[:, :99] = np.clip(PP[:, j, None] - KN[None, :99], 0, 1); X[:, 99 + 4 * j:99 + 4 * j + 4] = -C; rows.append(X * W[:, None]); rhs.append(np.zeros(n))
g = np.zeros((1, 115)); g[0, :99] = 1.0; rows.append(g * 1e3 * W.max()); rhs.append(np.array([99.0 * 1e3 * W.max()]))      # gauge: mean slope 1
X = np.concatenate(rows); y = np.concatenate(rhs); vis = (X ** 2).sum(0) > 1e-12; lb = np.concatenate([np.zeros(99), -np.inf * np.ones(16)])
x0 = np.linalg.lstsq(X[:, vis], y, rcond=1e-10)[0]; print('unconstrained LS: residual rms', np.sqrt(np.mean((X[:, vis] @ x0 - y)[:-1] ** 2)), '| negative slopes', int((x0[:int(vis[:99].sum())] < -1e-6).sum()))
r = lsq_linear(X[:, vis], y, bounds=(lb[vis], np.inf), method='bvls' if False else 'trf', tol=1e-12, max_iter=2000, lsmr_tol='auto'); x = np.zeros(115); x[vis] = r.x; dq = x[:99]; B = x[99:].reshape(4, 4)
q = np.concatenate([[0], np.cumsum(dq)]); res = np.abs(np.interp(PP, KN, q) - C @ B.T); print('fit residual / |B d1 coefficient|: quantiles 50/90/99/100% over states x columns:', np.quantile(res, [.5, .9, .99, 1]).round(5), '| bins fitted', int(vis[:99].sum()), '| plateaus', int((dq < 1e-9).sum()))
print('B rows = columns 44..47, coefficients of (1, d1, dask, dbid):'); print(B)
Bl = B[:, 1:]; print('Gram of the 4 covariate directions (columns of B without intercept):'); print(Bl.T @ Bl); print('Gram of rows:'); print(Bl @ Bl.T)
np.savez(f'/workspace/cx/qt5/dp_r{R}.npz', q=q, B=B)
