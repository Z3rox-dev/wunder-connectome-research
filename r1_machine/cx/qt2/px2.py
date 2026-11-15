"""Price block on one sequence: enumerate joint states (22 cols) in p-coordinates and the transitions, with the label moves. usage: px2.py SEQ [NTRANS]"""
import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
s = int(sys.argv[1]); NT = int(sys.argv[2]) if len(sys.argv) > 2 else 40
U = np.load('/workspace/cx/data/valid_unit.npy'); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); np.set_printoptions(linewidth=260, precision=3, suppress=True)
names = pf.schema.names; tc = [n for n in names if n not in FEATURE_COLUMNS]; print('non-feature columns:', tc, 'unit', U[s])
t = pf.read_row_group(s); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(22)]).astype(np.float64); P = ndtr(z) * 99
y = np.column_stack([t[n].to_numpy() for n in tc if n.startswith('t')]).astype(np.float64) if any(n.startswith('t') for n in tc) else None
st, inv, cnt = np.unique(P.round(4), axis=0, return_inverse=True, return_counts=True); o = np.argsort(-cnt); rank = np.empty(len(o), int); rank[o] = np.arange(len(o)); sid = rank[inv]
print('distinct joint states', len(st))
for k in o[:14]: print(f'  S{rank[k]:<2d} n={cnt[k]:6d}  bid {st[k][:11]}  ask {st[k][11:]}')
ch = np.flatnonzero(sid[1:] != sid[:-1]) + 1; print('transitions', len(ch))
if y is not None:
    dy = (y[1:] - y[:-1]) / U[s]
    for i in ch[:NT]: print(f'  row {i:5d}: S{sid[i-1]} -> S{sid[i]}   d(t0,t1)/unit = {dy[i-1].round(2)}   y/unit = {(y[i]/U[s]).round(2)}')
# transition counts
import collections; c = collections.Counter(zip(sid[ch - 1], sid[ch])); print('top transitions:', [(f'S{a}->S{b}', n) for (a, b), n in c.most_common(24)])
