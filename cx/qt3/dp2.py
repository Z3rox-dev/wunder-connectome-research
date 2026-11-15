"""Raw look: dp state names (pooled r3 i0 numbering), dv decoded volumes, price-block change flag, around rows with rarer dp states."""
import numpy as np, sys, pickle, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
sys.path.insert(0, '/workspace/cx/qt3'); import decode_trade as dt
np.set_printoptions(linewidth=250, precision=3, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
KN = {0: [17.5, 62., 41., 82.5], 1: [6.556, 73., 6.518, 31.366], 2: [6., 26., 72., 98.], 3: [5.481, 7.01, 72.991, 53.], 4: [7., 91., 5.393, 97.532], 5: [3., 51., 28., 94.], 6: [71.6, 53.198, 4.906, 8.], 7: [9., 53.336, 96.162, 26.385], 8: [32., 30.8, 74., 97.148],
      9: [52.676, 92., 8.22, 96.], 10: [32.255, 91.666, 91.162, 70.787], 11: [73.784, 30., 31., 71.152], 12: [5., 9.71, 97.572, 92.025], 13: [53.523, 90.33, 0.994, 72.539]}
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); s = int(sys.argv[1]); r = rv[s]; want = [int(x) for x in sys.argv[2].split(',')]; NS = int(sys.argv[3]) if len(sys.argv) > 3 else 6
t = pf.read_row_group(s, columns=FEATURE_COLUMNS[:112]); z = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS[:112]]); P = ndtr(z.astype(np.float64)) * 99
sid = np.full(len(z), -1); 
for k, v in KN.items(): sid[(np.abs(P[:, 44:48] - np.array(v)) < 2e-3).all(1)] = k
w = np.round(dt.decode_dv(z[:, 48:52], r)).astype(int); X = dt.volumes(w); pc = np.r_[False, (np.diff(z[:, :22], axis=0) != 0).any(1)]; vb = np.r_[False, (np.diff(z[:, 22:33], axis=0) != 0).any(1)]; va = np.r_[False, (np.diff(z[:, 33:44], axis=0) != 0).any(1)]
print('regime', r, 'seq', s, 'state counts', {k: int((sid == k).sum()) for k in KN}, 'unknown', int((sid < 0).sum()))
hits = np.flatnonzero(np.isin(sid, want) & (np.r_[0, sid[:-1]] == 0)); print('occurrences entered from rest:', len(hits))
for h in hits[:NS]:
    print('  ---')
    for i in range(h - 2, h + 5): print(f'   row {i}: dp S{sid[i]:<3d} P {np.round(P[i, 44:48], 2)} | buyvol(X1) {X[i, 0]:4d} sellvol(X2) {X[i, 2]:4d} | price-blk chg {"P" if pc[i] else "."} bid-vol chg {"b" if vb[i] else "."} ask-vol chg {"a" if va[i] else "."}')
