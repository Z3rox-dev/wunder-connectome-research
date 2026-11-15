import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
np.set_printoptions(linewidth=250, precision=3, suppress=True); R = 2
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
g = np.load('qpx2.npz'); q = g['q'][R]; A = [g['A0'], g['A1']]; nw = float(g['nw']); KN = np.arange(100.0); S = []
for s in np.flatnonzero(rv == R)[:40]:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(11, 22)]); S.append(ndtr(np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(11, 22)]).astype(np.float64)) * 99)
st, c = np.unique(np.round(np.concatenate(S), 6), axis=0, return_counts=True); m = (np.interp(st, KN, q) / nw) @ A[1].T; dev = np.abs(m - np.round(m)).max(1); o = np.argsort(-c)
print('knot steps dq for bins 90..98:', np.diff(q)[90:].round(3)); print('ask side, most frequent states: count | max deviation | P (11 cols) | decoded m')
for i in o[:14]: print(f'{c[i]:7d} | {dev[i]:.3f} | {st[i].round(2)} | {m[i].round(2)}')
bad = dev > .03; print('share of rows in non-integer states', c[bad].sum() / c.sum(), '| of which with a column above 98:', c[bad & (st > 98).any(1)].sum() / c[bad].sum(), '| bins holding columns of bad states (count of states):', np.bincount(np.floor(st[bad]).astype(int).ravel(), minlength=99)[80:])
