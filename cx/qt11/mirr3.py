"""r3, V2, in-period members: where does the mirror gain (QDFM - QDF, 3 seeds each) live?  Per-sequence EXACT contribution to the global metric (replace that sequence's QDF predictions by QDFM,
via sufficient statistics), concentration of the gain, and its relation to sequence features (exact decodes, valid fp32): i1 mid-move rate, i1 trade rate, a3 (calm), spread, |depth asym|, |imbalance|, cluster."""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
from scipy.stats import spearmanr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
sys.path.insert(0, '/workspace/cx'); from common import splits
sys.path.insert(0, '/workspace/cx/qt3'); import decode_trade as DT
KN = np.arange(100.0); UN = np.array([.125, .241, .469, .657]); r = 3
v4 = torch.load('/workspace/cx/runs/qtd_v4.pt', weights_only=False); L = v4['L'].numpy(); AV = v4['A'].numpy(); C0 = v4['c0'].numpy(); RK = v4['rank'].numpy(); SG = v4['sign'].numpy()
QV = np.stack([np.concatenate([[0], np.cumsum(np.exp(L[k]))]) + C0[k] for k in range(4)])
px = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); QP = np.asarray(px['q']); AP = [np.asarray(px['A0']), np.asarray(px['A1'])]; NW = float(px['nw'])
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - UN[None]), 1); V2 = np.asarray(splits()['v2']); CL = np.load('/workspace/cx/data/lt_cluster_valid.npy')
QD = '/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/q/'
A = {f: sum(np.load(QD + f'v2_{f}_s{sd}.npz')['v'].astype(np.float32) for sd in (96, 197, 300)) / 3 for f in ('QDF', 'QDFM')}
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); ks = np.flatnonzero(rv[V2] == r); stats = {f: [] for f in A}; F = []
for k in ks:
    s = int(V2[k]); t = pf.read_row_group(s); m = t['is_scored'].to_numpy().astype(bool); m[:99] = False
    y = np.clip(np.column_stack([t['t0'].to_numpy(), t['t1'].to_numpy()]).astype(np.float64)[m], -2, 2); w = np.abs(y)
    for f in A:
        p = np.clip(A[f][k][m].astype(np.float64), -2, 2); stats[f].append(np.stack([w.sum(0), (w * y).sum(0), (w * y * y).sum(0), (w * p).sum(0), (w * p * p).sum(0), (w * y * p).sum(0)]))
    X = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(112)]).astype(np.float64)[::4]; P = ndtr(X) * 99
    mb1 = np.round((np.interp(P[:, 52:63], KN, QP[r]) / NW) @ AP[0].T); mb = np.round((np.interp(P[:, 0:11], KN, QP[r]) / NW) @ AP[0].T); ma = np.round((np.interp(P[:, 11:22], KN, QP[r]) / NW) @ AP[1].T)
    w1 = DT.decode_dv(X[:, 100:104], r, integer=True); body = ((P[:, 22:44] >= 1) & (P[:, 22:44] <= 98)).all(1)
    vb = SG[0][RK[0]][None] * (np.interp(P[body, 22:33], KN, QV[r]) @ AV[0])[:, RK[0]]; va = SG[1][RK[1]][None] * (np.interp(P[body, 33:44], KN, QV[r]) @ AV[1])[:, RK[1]]
    imb = (vb[:, 0] - va[:, 0]) / np.maximum(vb[:, 0] + va[:, 0], 1) if body.any() else np.zeros(1)
    F.append([np.mean(mb1[:, 0] != 0), np.mean((w1[:, 0] > 0) | (w1[:, 2] > 0)), X[:, 107].mean(), np.mean(-(mb[:, 1] + ma[:, 1])), abs(np.mean(np.log2(np.maximum(vb, 1)) - np.log2(np.maximum(va, 1)))) if body.any() else 0, np.mean(np.abs(imb)), CL[s], m.sum()])
F = np.array(F); S = {f: np.stack(v) for f, v in stats.items()}      # (nseq, 6, 2)
def corr(T):
    W, Sy, Syy, Sp, Spp, Syp = T; return np.mean((Syp - Sy * Sp / W) / np.sqrt((Syy - Sy * Sy / W) * (Spp - Sp * Sp / W)))
tot0 = S['QDF'].sum(0); tot1 = S['QDFM'].sum(0); base = corr(tot0); full = corr(tot1)
contrib = np.array([corr(tot0 - S['QDF'][i] + S['QDFM'][i]) - base for i in range(len(ks))])
print(f'r3 V2: sequences {len(ks)}; QDF {base:.5f}, QDFM {full:.5f}, gain {full - base:+.5f}; sum of per-sequence contributions {contrib.sum():+.5f}')
o = np.argsort(-contrib); cs = np.cumsum(contrib[o]); print(f'   share of sequences with positive contribution {np.mean(contrib > 0):.3f}; top 10% of sequences give {cs[len(ks) // 10 - 1] / contrib.sum():.2f} of the total; top 25% {cs[len(ks) // 4 - 1] / contrib.sum():.2f}')
names = ['i1 mid moves/row', 'i1 trades/row', 'a3 (calm)', 'spread', '|depth asym| i0', '|imb1| i0']
for j, n in enumerate(names):
    rho = spearmanr(F[:, j], contrib).correlation; q = np.quantile(F[:, j], [1 / 3, 2 / 3]); parts = []
    for lo, hi, lab in ((-1e9, q[0], 'low'), (q[0], q[1], 'mid'), (q[1], 1e9, 'high')):
        sel = (F[:, j] >= lo) & (F[:, j] < hi); g = corr(S['QDFM'][sel].sum(0)) - corr(S['QDF'][sel].sum(0)); parts.append(f'{lab} {g:+.4f}')
    print(f'   {n:17s} Spearman(feature, contribution) {rho:+.3f} | gain within terciles: ' + ' '.join(parts), flush=True)
for c in (-1, 0, 1, 2):
    sel = F[:, 6] == c
    if sel.sum() > 3: print(f'   cluster {c}: n {sel.sum()}, gain within {corr(S["QDFM"][sel].sum(0)) - corr(S["QDF"][sel].sum(0)):+.4f}, share of total contribution {contrib[sel].sum() / contrib.sum():.2f}')
