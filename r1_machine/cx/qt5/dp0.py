"""Trade-price half (dp, cols 44-47): is the state a function of the exact price state?  For no-trade rows (dv at rest at t and t-1), tabulate the dp vector against (spread d1, dask, dbid) from the exact price decode.
usage: dp0.py REGIME NSEQ"""
import numpy as np, sys, torch, pyarrow.parquet as pq, collections
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
R = int(sys.argv[1]); NS = int(sys.argv[2]); np.set_printoptions(linewidth=250, precision=3, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
qp = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); PQ = qp['q'].numpy()[R]; PA = [(qp['A0'] / qp['nw']).numpy(), (qp['A1'] / qp['nw']).numpy()]; KN = np.arange(100.0)
T = collections.defaultdict(collections.Counter); nrow = 0; ntr = 0
for s in np.flatnonzero(rv == R)[:NS]:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(52)]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(52)]).astype(np.float64)
    mb = np.round(np.interp(ndtr(z[:, :11]) * 99, KN, PQ) @ PA[0].T); e = mb[:, 0]; d1 = -mb[:, 1]; dd = np.diff(d1, prepend=d1[0]); dask = e + dd; dbid = e - dd
    P = np.round(ndtr(z[:, 44:48]) * 99, 4); dv = z[:, 48:52]; rest = (dv == dv[0]).all(1) if False else (np.abs(dv - np.median(dv, 0)).max(1) < 1e-9); nt = rest & np.roll(rest, 1); nt[0] = False; nrow += len(nt) - 1; ntr += nt.sum()
    key = np.stack([d1, dask, dbid, np.roll(d1, 1)], 1)[nt]; Pn = P[nt]
    for k, p in zip(map(tuple, key), map(tuple, Pn)): T[k][p] += 1
print(f'r{R}: no-trade rows {ntr / nrow:.3f} | distinct (d1, dask, dbid, d1_prev) tuples {len(T)} | tuples with a UNIQUE dp vector: {np.mean([len(v) == 1 for v in T.values()]):.3f} | rows covered by the most frequent dp vector of their tuple: {sum(max(v.values()) for v in T.values()) / sum(sum(v.values()) for v in T.values()):.4f}')
top = sorted(T.items(), key=lambda kv: -sum(kv[1].values()))[:16]
for k, v in top: mc = v.most_common(2); print('  d1, dask, dbid, d1_prev =', np.array(k).astype(int), '| n', sum(v.values()), '| dp P =', np.array(mc[0][0]), f'({mc[0][1]})', ('| 2nd ' + str(np.array(mc[1][0])) + f' ({mc[1][1]})') if len(mc) > 1 else '')
