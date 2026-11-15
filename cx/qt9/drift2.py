"""(A2) Inside V2: does the error of IN-PERIOD members depend on the distance of the sequence from the train distribution?  Per sequence: mean log2 best-level volumes of i0 (bid+ask),
mean spread (half ticks), activity (mean a3 z); distance = |z-score| vs the TRAIN sequences of the same regime (fp16 decode for both).  Score = official metric pooled over the rows of each
tercile of distance, per regime; also signed (deeper / shallower than train)."""
import numpy as np, sys, torch
from scipy.special import ndtr
sys.path.insert(0, '/workspace/cx'); from common import splits, wcorr_np
KN = np.arange(100.0); UN = np.array([.125, .241, .469, .657])
v4 = torch.load('/workspace/cx/runs/qtd_v4.pt', weights_only=False); L = v4['L'].numpy(); AV = v4['A'].numpy(); C0 = v4['c0'].numpy(); RK = v4['rank'].numpy(); SG = v4['sign'].numpy()
QV = np.stack([np.concatenate([[0], np.cumsum(np.exp(L[r]))]) + C0[r] for r in range(4)])
px = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); QP = np.asarray(px['q']); AP = [np.asarray(px['A0']), np.asarray(px['A1'])]; NW = float(px['nw'])
def seqstats(x, r):
    P = ndtr(x.astype(np.float64)) * 99
    vb = SG[0][RK[0]][None] * (np.interp(P[:, 22:33], KN, QV[r]) @ AV[0])[:, RK[0]]; va = SG[1][RK[1]][None] * (np.interp(P[:, 33:44], KN, QV[r]) @ AV[1])[:, RK[1]]
    lv = np.log2(np.maximum(np.r_['1', vb[:, :3], va[:, :3]], 1)).mean()
    mb = np.round((np.interp(P[:, 0:11], KN, QP[r]) / NW) @ AP[0].T); ma = np.round((np.interp(P[:, 11:22], KN, QP[r]) / NW) @ AP[1].T)
    return np.array([lv, np.mean(-(mb[:, 1] + ma[:, 1])), np.mean(x[:, 107].astype(np.float64))])
ST = {}
for nm in ('train', 'valid'):
    X = np.load(f'/workspace/cx/data/{nm}_x.npy', mmap_mode='r'); un = np.load(f'/workspace/cx/data/{nm}_unit.npy'); rg = np.argmin(np.abs(un[:, None] - UN[None]), 1)
    idx = np.arange(X.shape[0]) if nm == 'valid' else np.arange(0, X.shape[0], 3)
    ST[nm] = (idx, rg[idx], np.array([seqstats(np.asarray(X[s, ::10]), rg[s]) for s in idx])); print(nm, 'stats done', flush=True)
np.savez('/workspace/cx/qt9/seqstats.npz', tr_idx=ST['train'][0], tr_r=ST['train'][1], tr=ST['train'][2], va_r=ST['valid'][1], va=ST['valid'][2])
QD = '/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/q/'; V2 = np.asarray(splits()['v2']); p = np.zeros((len(V2), 20000, 2), np.float32)
for f in ('QDF', 'QDFM'):
    for sd in (96, 197, 300): p += np.load(QD + f'v2_{f}_s{sd}.npz')['v'].astype(np.float32) / 6
Y = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r'); _, va_r, va = ST['valid']; _, tr_r, tr = ST['train']
names = ['log2 vol L1-3', 'spread', 'activity a3']
for r in range(4):
    T = tr[tr_r == r]; mu = T.mean(0); sd = T.std(0) + 1e-9; ks = np.flatnonzero(va_r[V2] == r); Z = (va[V2[ks]] - mu) / sd
    print(f'=== r{r}: V2 seqs {len(ks)} | mean z of V2 vs train: ' + ', '.join(f'{n} {Z[:, j].mean():+.2f}' for j, n in enumerate(names)))
    for j, n in enumerate(names):
        q = np.quantile(Z[:, j], [1 / 3, 2 / 3]); out = []
        for lo, hi, lab in ((-1e9, q[0], 'low'), (q[0], q[1], 'mid'), (q[1], 1e9, 'high')):
            sel = ks[(Z[:, j] >= lo) & (Z[:, j] < hi)]; yy = []; pp = []
            for k in sel:
                m = np.asarray(M[V2[k]]).astype(bool); m[:99] = False; yy.append(np.asarray(Y[V2[k]], np.float64)[m]); pp.append(p[k][m])
            yy = np.concatenate(yy); pp = np.concatenate(pp); out.append(f'{lab} (z {Z[(Z[:, j] >= lo) & (Z[:, j] < hi), j].mean():+.2f}) {np.mean([wcorr_np(yy[:, t], pp[:, t]) for t in (0, 1)]):.4f}')
        print(f'   {n:14s} terciles: ' + ' | '.join(out), flush=True)
