"""Labels vs the exact quote path.  mid path M (half ticks) = cumsum of the echo source; ask = M + d1, bid = M - d1.  P0 = ask + t0/unit*k, P1 = bid - t1/unit*k: are these future prices?  usage: lab0.py SEQ T0 N"""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
s = int(sys.argv[1]); T0 = int(sys.argv[2]); N = int(sys.argv[3]); np.set_printoptions(linewidth=250, precision=2, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); R = int(np.argmin(np.abs(U[s] - np.array([.125, .241, .469, .657])))); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
qp = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); A0 = (qp['A0'] / qp['nw']).numpy(); KN = np.arange(100.0)
t = pf.read_row_group(s); z = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS[:11]]).astype(np.float64); m = np.round(np.interp(ndtr(z) * 99, KN, qp['q'].numpy()[R]) @ A0.T); e = m[:, 0]; d1 = -m[:, 1]
y = np.column_stack([t['t0'].to_numpy(), t['t1'].to_numpy()]).astype(np.float64) / U[s]; sc = t['is_scored'].to_numpy() if 'is_scored' in t.schema.names else None
print('regime', R, 'unit', U[s], '| y/unit integer share', np.mean(np.abs(y - np.round(y)) < 1e-3).round(4), '| y*2/unit integer share', np.mean(np.abs(2 * y - np.round(2 * y)) < 1e-3).round(4), '| echo values', np.unique(e)[:9], '| d1 values', np.unique(d1)[:8])
for sgn in (1, -1):
    M = np.cumsum(sgn * e); ask = M + d1; bid = M - d1
    for k in (1, 2):
        P0 = ask + k * y[:, 0]; P1 = bid - k * y[:, 1]; print(f'echo sign {sgn:+d}, label unit = 1/{k} half tick... P0 changes on {np.mean(np.diff(P0) != 0):.3f} of rows, P1 on {np.mean(np.diff(P1) != 0):.3f}; quote changes on {np.mean((np.diff(ask) != 0) | (np.diff(bid) != 0)):.3f} | P0 == P1: {np.mean(P0 == P1):.3f} | P0 - P1 values {np.unique(np.round(P0 - P1, 2))[:9]}')
M = np.cumsum(e); ask = M + d1; bid = M - d1; best = None
print('  row   ask   bid | t0u  t1u |  ask+t0u  bid-t1u | ask+2t0u bid-2t1u')
for i in range(T0, T0 + N):
    if i == T0 or ask[i] != ask[i - 1] or bid[i] != bid[i - 1] or (y[i] != y[i - 1]).any(): print(f'{i:6d} {ask[i]:5.0f} {bid[i]:5.0f} | {y[i, 0]:5.1f} {y[i, 1]:5.1f} | {ask[i] + y[i, 0]:7.1f} {bid[i] - y[i, 1]:7.1f} | {ask[i] + 2 * y[i, 0]:7.1f} {bid[i] - 2 * y[i, 1]:7.1f}')
