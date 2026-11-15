"""Labels: reference prices P0 = ask + 2*t0/unit, P1 = bid - 2*t1/unit (half ticks).  When do they change, and which future price are they?  usage: lab1.py SEQ"""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
s = int(sys.argv[1]); np.set_printoptions(linewidth=250, precision=3, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); R = int(np.argmin(np.abs(U[s] - np.array([.125, .241, .469, .657])))); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
qp = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); A0 = (qp['A0'] / qp['nw']).numpy(); KN = np.arange(100.0)
t = pf.read_row_group(s); z = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS[:11]]).astype(np.float64); m = np.round(np.interp(ndtr(z) * 99, KN, qp['q'].numpy()[R]) @ A0.T); e = m[:, 0]; d1 = -m[:, 1]
y = np.round(np.column_stack([t['t0'].to_numpy(), t['t1'].to_numpy()]).astype(np.float64) / U[s]); M = np.cumsum(e); ask = M + d1; bid = M - d1; P0 = ask + 2 * y[:, 0]; P1 = bid - 2 * y[:, 1]; ex = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS[104:112]]).astype(np.float64)
c0 = np.flatnonzero(np.diff(P0) != 0) + 1; c1 = np.flatnonzero(np.diff(P1) != 0) + 1; print(f'regime {R} seq {s}: P0 changes {len(c0)}, P1 changes {len(c1)}, common rows {len(np.intersect1d(c0, c1))} | row gaps between P0 changes: quantiles 10/50/90 {np.quantile(np.diff(c0), [.1, .5, .9])} | P0 values range {P0.min()}..{P0.max()}, mid range {M.min()}..{M.max()}')
# is P a future quote?  first future row where ask == P0 (or bid == P0, or mid == P0)
def first_hit(P, series, i): j = np.flatnonzero(series[i:] == P[i]); return j[0] if len(j) else -1
rs = np.random.RandomState(0); idx = np.sort(rs.choice(len(P0) - 1, 12, replace=False)); print('sample rows: row | ask bid | P0 P1 | rows until ask==P0, bid==P0, ask==P1, bid==P1 | rows until the next P0 change, next P1 change')
for i in idx: print(f'   {i:6d} | {ask[i]:5.0f} {bid[i]:5.0f} | {P0[i]:5.0f} {P1[i]:5.0f} | {first_hit(P0, ask, i):6d} {first_hit(P0, bid, i):6d} {first_hit(P1, ask, i):6d} {first_hit(P1, bid, i):6d} | {(c0[c0 > i][0] - i) if (c0 > i).any() else -1:6d} {(c1[c1 > i][0] - i) if (c1 > i).any() else -1:6d}')
print('at P0 change rows: row, ask, bid (row before -> row), P0 before -> after; first 14'); 
for i in c0[:14]: print(f'   {i:6d}: ask {ask[i-1]:4.0f}->{ask[i]:4.0f} bid {bid[i-1]:4.0f}->{bid[i]:4.0f} | P0 {P0[i-1]:4.0f}->{P0[i]:4.0f} | P1 {P1[i-1]:4.0f}->{P1[i]:4.0f} | y {y[i-1]} -> {y[i]} | extras at row {ex[i].round(2)}')
