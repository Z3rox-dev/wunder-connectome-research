"""dp half, step 2: with the r1 map and the three directions (d1: a-b, dask, dbid), look at ALL rows (trade rows too): coordinates along the three known directions and along the 4th orthogonal one."""
import numpy as np, sys, torch, pyarrow.parquet as pq, collections
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
sys.path.insert(0, '/workspace/cx/qt3'); import decode_trade as DT
R = 1; np.set_printoptions(linewidth=250, precision=3, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
qp = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); PQ = qp['q'].numpy()[R]; PA0 = (qp['A0'] / qp['nw']).numpy(); KN = np.arange(100.0)
g = np.load('dp_r1.npz'); q = g['q']; B = g['B']; c = np.sqrt((B[:, 2] ** 2).sum()); ic = B[:, 0].mean(); V = B[:, 1:] / c; print('unit c', c, '| intercepts', B[:, 0], '| norms^2 of the directions (d1, dask, dbid):', (V ** 2).sum(0), '| cross products', (V.T @ V)[np.triu_indices(3, 1)])
E = np.stack([V[:, 0] / np.sqrt(2), V[:, 1], V[:, 2]], 1); nvec = np.linalg.svd(np.concatenate([E, np.zeros((4, 1))], 1))[0][:, 3]; nvec = nvec / np.linalg.norm(nvec); print('4th direction n:', nvec, '| orthogonality', (E.T @ nvec).round(6))
rowsN = []; rowsT = []
for s in np.flatnonzero(rv == R)[30:42]:
    cols = list(range(0, 11)) + list(range(44, 52)); t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c_] for c_ in cols]); z = np.column_stack([t[FEATURE_COLUMNS[c_]].to_numpy() for c_ in cols]).astype(np.float64)
    mb = np.round(np.interp(ndtr(z[:, :11]) * 99, KN, PQ) @ PA0.T); e = mb[:, 0]; d1 = -mb[:, 1]; dd = np.diff(d1, prepend=d1[0]); P = ndtr(z[:, 11:15]) * 99; ok = (P.min(1) > 1) & (P.max(1) < 98)
    u = (np.interp(P, KN, q) - ic) / c; co = np.stack([u @ E[:, 0] * np.sqrt(2) / 2 * 1.0, u @ E[:, 1], u @ E[:, 2], u @ nvec], 1)      # (a-b)/2 = d1 on quiet rows, dask, dbid, coordinate along n
    w = np.round(DT.decode_dv(z[:, 15:19].astype(np.float32), R)); X = DT.volumes(w); tr = (np.abs(X[:, [0, 2]]) > .5).any(1); trp = (np.abs(X[:, [1, 3]]) > .5).any(1)
    rowsN.append(np.column_stack([co, d1, e + dd, e - dd])[ok & ~tr & ~trp]); rowsT.append(np.column_stack([co, d1, e + dd, e - dd, X])[ok & (tr | trp)])
N = np.concatenate(rowsN); T = np.concatenate(rowsT); print(f'quiet rows {len(N)}: max |coords - (d1, dask, dbid)| = {np.abs(N[:, :3] - N[:, 4:7]).max():.4f} | |coordinate along n| max {np.abs(N[:, 3]).max():.4f}')
print(f'trade rows (trade at t or t-1) {len(T)}: coordinate along n: integer*sqrt2/2 within .02: {np.mean(np.abs(T[:, 3] * np.sqrt(2) - np.round(T[:, 3] * np.sqrt(2))) < .03):.3f}, integer within .02: {np.mean(np.abs(T[:, 3] - np.round(T[:, 3])) < .02):.3f} | (a-b)/2 integer or half-integer: {np.mean(np.abs(T[:, 0] * 2 - np.round(T[:, 0] * 2)) < .03):.3f} | dask coord integer {np.mean(np.abs(T[:, 1] - np.round(T[:, 1])) < .02):.3f} | dbid coord integer {np.mean(np.abs(T[:, 2] - np.round(T[:, 2])) < .02):.3f}')
a_ = T[:, 0] + T[:, 3] / np.sqrt(2); b_ = -T[:, 0] + T[:, 3] / np.sqrt(2); print('a = (a-b)/2 + n/sqrt2, b = -(a-b)/2 + n/sqrt2: integer shares', np.mean(np.abs(a_ - np.round(a_)) < .03).round(3), np.mean(np.abs(b_ - np.round(b_)) < .03).round(3))
print('columns: a, b, dask-coord, dbid-coord | d1, dask, dbid (price block) | X1(t), X1(t-1), X2(t), X2(t-1)')
for i in np.random.RandomState(0).permutation(len(T))[:22]: print(np.array([a_[i], b_[i], T[i, 1], T[i, 2]]).round(2), '|', T[i, 4:7].astype(int), '|', T[i, 7:11].astype(int))
