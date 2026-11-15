"""What drives the scoring mask?  valid fp32, exact decodes.  Per regime: AUC of single features for is_scored (rows >= 99), and P(scored) by sign of the asymmetric features.
Features: best-level volumes vb1/va1 and imbalance (qtd_v4), spread (qpx_v2), last mid-move sign (sign of the last non-zero bid echo), last trade side (qt3 dv decode), a3, a5, a6 (z), dt (a0),
FUTURE references: rows to next label change, |t0|, |t1|, t0 - t1."""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
sys.path.insert(0, '/workspace/cx/qt3'); import decode_trade as DT
KN = np.arange(100.0)
v4 = torch.load('/workspace/cx/runs/qtd_v4.pt', weights_only=False); L = v4['L'].numpy(); AV = v4['A'].numpy(); C0 = v4['c0'].numpy(); RK = v4['rank'].numpy(); SG = v4['sign'].numpy()
QV = np.stack([np.concatenate([[0], np.cumsum(np.exp(L[r]))]) + C0[r] for r in range(4)])
px = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); QP = np.asarray(px['q']); AP = [np.asarray(px['A0']), np.asarray(px['A1'])]; NW = float(px['nw'])
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
NS = int(sys.argv[1])
def ffill_sign(x):
    idx = np.where(x != 0, np.arange(len(x)), 0); np.maximum.accumulate(idx, out=idx); return np.sign(x[idx])
for R in range(4):
    F = {}; Y = []
    for s in np.flatnonzero(rv == R)[:NS]:
        t = pf.read_row_group(int(s)); X = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(112)]).astype(np.float64); m = t['is_scored'].to_numpy().astype(bool)
        y = np.column_stack([t['t0'].to_numpy(), t['t1'].to_numpy()]).astype(np.float64) / U[s]; P = ndtr(X) * 99
        vb = SG[0][RK[0]][None] * (np.interp(P[:, 22:33], KN, QV[R]) @ AV[0])[:, RK[0]]; va = SG[1][RK[1]][None] * (np.interp(P[:, 33:44], KN, QV[R]) @ AV[1])[:, RK[1]]
        mb = (np.interp(P[:, 0:11], KN, QP[R]) / NW) @ AP[0].T; ma = (np.interp(P[:, 11:22], KN, QP[R]) / NW) @ AP[1].T
        w = DT.decode_dv(X[:, 48:52], R, integer=True); tside = np.where(w[:, 0] > 0, 1.0, np.where(w[:, 2] > 0, -1.0, 0.0))      # +1 buy (ask side), -1 sell
        lab = np.r_[(y[1:] != y[:-1]).any(1), True]; nxt = np.zeros(len(y)); c = 0
        for i in range(len(y) - 1, -1, -1): c = 0 if lab[i] else c + 1; nxt[i] = c
        f = {'vb1': np.log2(np.maximum(vb[:, 0], 1)), 'va1': np.log2(np.maximum(va[:, 0], 1)), 'imb1 (b-a)': (vb[:, 0] - va[:, 0]) / np.maximum(vb[:, 0] + va[:, 0], 1),
             'imb1-3': (vb[:, :3].sum(1) - va[:, :3].sum(1)) / np.maximum(vb[:, :3].sum(1) + va[:, :3].sum(1), 1), 'spread': -(np.round(mb[:, 1]) + np.round(ma[:, 1])),
             'last mid move': ffill_sign(np.round(mb[:, 0])), 'last trade side': ffill_sign(tside), 'a3 slow act': X[:, 107], 'a5 since trade': X[:, 109], 'a6 since quote': X[:, 110], 'a0 dt': X[:, 104],
             'FUT rows to label chg': nxt, 'FUT |t0|': np.abs(y[:, 0]), 'FUT |t1|': np.abs(y[:, 1]), 'FUT t0-t1': y[:, 0] - y[:, 1]}
        for k, v in f.items(): F.setdefault(k, []).append(v[99:])
        Y.append(m[99:])
    Y = np.concatenate(Y); print(f'=== R{R}: rows {len(Y)}, scored {Y.mean():.4f}')
    for k in F:
        v = np.concatenate(F[k]); a = roc_auc_score(Y, v); line = f'   {k:22s} AUC {a:.3f}'
        if k in ('imb1 (b-a)', 'imb1-3', 'last mid move', 'last trade side', 'FUT t0-t1'):
            line += f' | P(scored | <0) {Y[v < 0].mean():.4f}  P(scored | >0) {Y[v > 0].mean():.4f}'
        print(line, flush=True)
