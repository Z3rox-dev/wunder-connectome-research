"""Build runs/qpx.pt: exact decode tables of the PRICE block (qt2/qpx2.npz: knots per regime, rotations) and of the trade-VOLUME half (qt3/trade_decode.pt).
Price sources per side: [echo (mid change of the row, half ticks), 10 level distances from the mid in rank order (half ticks, stored with a minus sign)].  r3: map = monotone interpolation through the base-state
anchors (APPROXIMATE: the large-tick book has too few states to fit all bins; r0/r1 are exact on 99.98-100% of rows, r2 on 99.1% of body rows)."""
import numpy as np, torch, sys, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
g = np.load('/workspace/cx/qt2/qpx2.npz'); Q = g['q'].copy(); A = [g['A0'], g['A1']]; nw = float(g['nw']); KN = np.arange(100.0)
MB = [np.array([0, -5, -3, -1, -9, -7, -11, -19, -17, -15, -13.]), np.array([0, -5, -3, -1, -11, -19, -9, -7, -17, -13, -15.])]
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
P = np.concatenate([ndtr(np.column_stack([pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(22)])[FEATURE_COLUMNS[c]].to_numpy() for c in range(22)]).astype(np.float64)) * 99 for s in np.flatnonzero(rv == 3)[:10]])
st, c = np.unique(np.round(P, 6), axis=0, return_counts=True); pa = st[c.argmax()]; ua = np.concatenate([nw * (MB[0] @ A[0]), nw * (MB[1] @ A[1])]); o = np.argsort(pa); assert (np.diff(ua[o]) > 0).all()
sl = np.median(np.diff(ua[o]) / np.diff(pa[o])); q = np.interp(KN, pa[o], ua[o]); q[KN < pa[o][0]] = ua[o][0] - (pa[o][0] - KN[KN < pa[o][0]]) * sl; q[KN > pa[o][-1]] = ua[o][-1] + (KN[KN > pa[o][-1]] - pa[o][-1]) * sl; Q[3] = q
ORD = [np.concatenate([[0], np.argsort(-MB[sd][1:]) + 1]) for sd in (0, 1)]; Ar = [A[sd][ORD[sd]] for sd in (0, 1)]
t = torch.load('/workspace/cx/qt3/trade_decode.pt', weights_only=False)['dv']
torch.save({'q': torch.tensor(Q), 'A0': torch.tensor(Ar[0]), 'A1': torch.tensor(Ar[1]), 'nw': nw, 'dvG': t['G'].double(), 'dvQ': t['Q'].double()}, '/workspace/cx/runs/qpx.pt')
u = np.interp(st[c.argmax()][None], KN, Q[3]) / nw; print('r3 base decoded: bid', (u[:, :11] @ Ar[0].T).round(3), 'ask', (u[:, 11:] @ Ar[1].T).round(3)); print('saved runs/qpx.pt; knots range per regime', Q.min(1).round(1), Q.max(1).round(1))
