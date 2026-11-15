import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
np.set_printoptions(linewidth=250, precision=3, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); g = np.load('qpx2.npz'); Q = g['q']; A = [g['A0'], g['A1']]; nw = float(g['nw']); KN = np.arange(100.0)
MB = [np.array([0, -5, -3, -1, -9, -7, -11, -19, -17, -15, -13.]), np.array([0, -5, -3, -1, -11, -19, -9, -7, -17, -13, -15.])]; ORD = [np.argsort(-MB[sd][1:]) + 1 for sd in (0, 1)]; print('rank order of source positions: bid', ORD[0], 'ask', ORD[1])
for R in (0, 1, 2):
    mono = []; eb = []; ea = []; d1 = []; gaps = []
    for s in np.flatnonzero(rv == R)[20:26]:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(22)]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(22)]).astype(np.float64); u = np.interp(ndtr(z) * 99, KN, Q[R]) / nw
        mb = np.round(u[:, :11] @ A[0].T); ma = np.round(u[:, 11:] @ A[1].T); db = -mb[:, ORD[0]]; da = -ma[:, ORD[1]]; mono.append((np.diff(db, axis=1) > 0).all(1) & (np.diff(da, axis=1) > 0).all(1)); eb.append(mb[:, 0]); ea.append(ma[:, 0]); d1.append(np.stack([db[:, 0], da[:, 0]], 1)); gaps.append(np.diff(db, axis=1))
    mono = np.concatenate(mono); eb = np.concatenate(eb); ea = np.concatenate(ea); d1 = np.concatenate(d1); gaps = np.concatenate(gaps)
    print(f'r{R}: levels strictly increasing in rank order on both sides: {mono.mean():.4f} | echo bid == -echo ask: {(eb == -ea).mean():.4f}, bid == ask: {(eb == ea).mean():.4f}, nonzero {np.mean(eb != 0):.3f} | best distances equal on the two sides: {(d1[:, 0] == d1[:, 1]).mean():.4f}')
    print('   best distance (half ticks) quantiles 5/50/95/99.9%:', np.quantile(d1[:, 0], [.05, .5, .95, .999]), '| gap quantiles 50/90/99/99.99%:', np.quantile(gaps, [.5, .9, .99, .9999]), '| deepest level 99.9%:', np.quantile(d1[:, 0] + gaps.sum(1), .999))
d = torch.load('/workspace/cx/qt3/trade_decode.pt'); print({k: (tuple(v.shape) if hasattr(v, 'shape') else v) for k, v in d.items()})
