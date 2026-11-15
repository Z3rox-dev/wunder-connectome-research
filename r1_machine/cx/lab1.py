"""UPPER BOUND for within-sequence online learning: does the history of TRUE labels of earlier rows of the same sequence (lagged by L rows)
add information at scored rows beyond the belief of an honest model?  (labels at lag L may still be unresolved -> optimistic bound.)
usage: python lab1.py REG BASEFILE   -> writes /dev/shm/lvl/r{REG+10}.npz = r{REG}.npz (V2 rows) + lab{L}_* columns; then run lvl7.py REG+10 BASEFILE LAB..=lab.._*"""
import numpy as np, sys
REG = int(sys.argv[1]); BASE = sys.argv[2]; D = '/workspace/cx/data/'
d = np.load(f'/dev/shm/lvl/r{REG}.npz'); seq = d['seq']; row = d['row']; F = d['F']; y = d['y']; FN = list(d['names'])
r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); V2 = np.sort(vp[936:]); use = np.isin(seq, V2); seq = seq[use]; row = row[use]; F = F[use]; y = y[use]
P = np.load(BASE, mmap_mode='r'); Y = np.load(D + 'valid_y.npy', mmap_mode='r'); WIN = [(16, 48), (64, 192), (256, 768), (1024, 4096)]
QN = ['amp0', 'amp1', 'sl0', 'sl1', 'b0', 'b1', 'mdy', 'mady', 'magr', 'runr', 'me0', 'me1']; G = np.full((len(seq), len(WIN) * len(QN)), np.nan, np.float32); names = [f'lab{L}_{q}' for L, W in WIN for q in QN]
for s in np.unique(seq):
    i = np.flatnonzero(seq == s); t = row[i].astype(np.int64); yy = np.clip(np.asarray(Y[s]).astype(np.float64), -2, 2); pp = np.clip(np.asarray(P[s]).astype(np.float64), -2, 2); yy[:99] = 0; pp[:99] = 0
    w = np.abs(yy); dy = yy[:, 0] - yy[:, 1]; ady = np.abs(dy); agr = np.sign(dy) * np.sign(pp[:, 0] - pp[:, 1]) * ady; run = (yy.max(1) > 1e-6).astype(np.float64); e = yy - pp
    q = np.stack([w[:, 0], w[:, 1], w[:, 0] * yy[:, 0] * pp[:, 0], w[:, 1] * yy[:, 1] * pp[:, 1], w[:, 0] * pp[:, 0] ** 2, w[:, 1] * pp[:, 1] ** 2, w[:, 0] * e[:, 0], w[:, 1] * e[:, 1], dy, ady, agr, run, e[:, 0], e[:, 1], (np.arange(len(dy)) >= 99).astype(np.float64)], 1)
    S = np.concatenate([np.zeros((1, q.shape[1])), np.cumsum(q, 0)], 0)
    for k, (L, W) in enumerate(WIN):
        b = np.maximum(t - L, 0); a = np.maximum(t - L - W, 0); Z = S[b] - S[a]; n = Z[:, 14]; ok = n >= min(W, 32) / 2; n = np.maximum(n, 1); eps = 1e-9
        f = np.stack([Z[:, 0] / n, Z[:, 1] / n, Z[:, 2] / (Z[:, 4] + eps), Z[:, 3] / (Z[:, 5] + eps), Z[:, 6] / (Z[:, 0] + eps), Z[:, 7] / (Z[:, 1] + eps), Z[:, 8] / n, Z[:, 9] / n, Z[:, 10] / (Z[:, 9] + eps), Z[:, 11] / n, Z[:, 12] / n, Z[:, 13] / n], 1)
        f[~ok] = np.nan; G[i, k * len(QN):(k + 1) * len(QN)] = np.clip(f, -50, 50)
np.savez(f'/dev/shm/lvl/r{REG + 10}.npz', seq=seq, row=row, F=np.concatenate([F, G], 1), y=y, names=np.array(FN + names))
print('written', f'/dev/shm/lvl/r{REG + 10}.npz', G.shape, 'nan share', float(np.isnan(G).mean()))
