"""Volume sources vs trades.  On rows with a trade on one side (dv decode: X1 or X2 > 0, nothing at t-1) and an unchanged price block, compare the integer increments of the 11 sources of each side with the traded size.
usage: vtrade.py REGIME INSTR NSEQ UNIT"""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
sys.path.insert(0, '/workspace/cx/qt3'); import decode_trade as DT
R = int(sys.argv[1]); I = int(sys.argv[2]); NS = int(sys.argv[3]); unit = float(sys.argv[4]); np.set_printoptions(linewidth=250, precision=2, suppress=True); lo0 = 52 * I
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
qv = torch.load('/workspace/cx/runs/qtd.pt'); sl = np.exp(qv['L'].double().numpy())[R]; cum = np.concatenate([[0], np.cumsum(sl)]); VA = qv['A'].double().numpy(); rows = {('X1', 0): [], ('X1', 1): [], ('X2', 0): [], ('X2', 1): []}
for s in np.flatnonzero(rv == R)[:NS]:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(lo0, lo0 + 52)]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(lo0, lo0 + 52)]).astype(np.float64)
    X = DT.volumes(np.round(DT.decode_dv(z[:, 48:52].astype(np.float32), R))); same = np.concatenate([[False], (z[1:, :22] == z[:-1, :22]).all(1)])
    for sd in (0, 1):
        pc = ndtr(z[:, 22 + 11 * sd:33 + 11 * sd]) * 99; j = np.clip(np.floor(pc), 0, 98).astype(int); n = ((cum[j] + (pc - j) * sl[j]) @ VA[2 * I + sd]) / unit; body = (pc.min(1) > 1) & (pc.max(1) < 98); d = np.concatenate([np.zeros((1, 11)), np.diff(n, axis=0)]); ok = same & body & np.concatenate([[False], body[:-1]])
        for nm, k, ko in (('X1', 0, 2), ('X2', 2, 0)):
            m = ok & (X[:, k] > 0) & (X[:, k + 1] == 0) & (X[:, ko] == 0) & (X[:, ko + 1] == 0); rows[(nm, sd)].append(np.column_stack([X[m, k], d[m]]))
for (nm, sd), v in rows.items():
    v = np.concatenate(v); x = v[:, 0]; d = np.round(v[:, 1:]); print(f'r{R} i{I} trade {nm} (n={len(v)}), side {sd} sources: share of rows with a change:', (d != 0).mean(0).round(2))
    if len(v) < 50: continue
    for a in np.flatnonzero((d != 0).mean(0) > .2):
        r_ = d[:, a] / x; vals, c = np.unique(np.round(r_, 3), return_counts=True); o = np.argsort(-c)[:4]; print(f'     source {a}: most common ratios increment / traded lots: {[(float(vals[i]), round(c[i] / len(x), 2)) for i in o]} | most common increments {[(int(a_), round(b_ / len(x), 2)) for a_, b_ in zip(*[arr[np.argsort(-np.unique(d[:, a], return_counts=True)[1])[:4]] for arr in np.unique(d[:, a], return_counts=True)])]}')
