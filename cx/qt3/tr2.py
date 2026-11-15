"""Raw look at one sequence: dp state ids (by frequency), dv P values, whether price block / volume block changed on the row."""
import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); np.set_printoptions(linewidth=250, precision=3, suppress=True)
s = int(sys.argv[1]); a = int(sys.argv[2]); b = int(sys.argv[3])
t = pf.read_row_group(s, columns=FEATURE_COLUMNS[:112]); z = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS[:112]]).astype(np.float64); P = ndtr(z) * 99
dp = np.round(P[:, 44:48], 3); dv = np.round(P[:, 48:52], 3)
us, inv, cnt = np.unique(dp, axis=0, return_inverse=True, return_counts=True); rank = np.argsort(np.argsort(-cnt)); sid = rank[inv]
print('regime', rv[s], 'dp states', len(us)); o = np.argsort(-cnt)
for k in o[:14]: print('  state', rank[k], 'share %.3f' % (cnt[k] / len(dp)), us[k])
pc = (np.diff(z[:, 0:22], axis=0) != 0).any(1); vc = (np.diff(z[:, 22:44], axis=0) != 0).any(1); dpc = (np.diff(z[:, 44:48], axis=0) != 0).any(1); dvc = (np.diff(z[:, 48:52], axis=0) != 0).any(1); xc = np.diff(z[:, 104:112], axis=0)
print('rows: price-block change %.3f, volume-block change %.3f, dp change %.3f, dv change %.3f' % (pc.mean(), vc.mean(), dpc.mean(), dvc.mean()))
print('P(dp change | price change) %.3f, P(price change | dp change) %.3f, P(dv nonrest | dp change) %.3f, P(dp change | dv nonrest row) %.3f' % (dpc[pc].mean(), pc[dpc].mean(), (np.abs(dv[1:, 0] - dv[0, 0]) > 0)[dpc].mean() if False else 0, 0))
rest = np.round(np.median(dv, 0), 3); nr = (dv != rest).any(1)
print('dv rest', rest, 'nonrest share %.3f | P(dp changed on a dv-nonrest row) %.3f | P(vol changed on dv-nonrest row) %.3f | P(price changed on dv-nonrest row) %.3f' % (nr.mean(), dpc[nr[1:]].mean(), vc[nr[1:]].mean(), pc[nr[1:]].mean()))
print('transition counts among top 8 dp states (row t -> t+1, only changes):'); T = np.zeros((8, 8), int)
for i, j in zip(sid[:-1], sid[1:]):
    if i != j and i < 8 and j < 8: T[i, j] += 1
print(T)
print('row | dp state | dv P | price chg | vol chg | extras a0..a7 (z)')
for i in range(a, b): print(i, sid[i], dv[i] if nr[i] else '   .', 'P' if i and pc[i - 1] else ' ', 'V' if i and vc[i - 1] else ' ', np.round(z[i, 104:112], 2))
