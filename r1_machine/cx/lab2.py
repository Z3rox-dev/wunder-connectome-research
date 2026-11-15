"""UPPER BOUND for within-sequence online learning, lag measured in i0 QUOTE CHANGES (labels of rows followed by >= K quote changes are essentially resolved):
history of TRUE labels of earlier rows of the same sequence, windows [K, K + 3K) quote changes back.
usage: python lab2.py REG BASEFILE -> /dev/shm/lvl/r{REG+20}.npz with lq{K}_* columns; then lvl7.py REG+20 BASEFILE LQ4=lq4_* ..."""
import numpy as np, sys
REG = int(sys.argv[1]); BASE = sys.argv[2]; D = '/workspace/cx/data/'
d = np.load(f'/dev/shm/lvl/r{REG}.npz'); seq = d['seq']; row = d['row']; F = d['F']; y = d['y']; FN = list(d['names'])
r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); V2 = np.sort(vp[936:]); use = np.isin(seq, V2); seq = seq[use]; row = row[use]; F = F[use]; y = y[use]
P = np.load(BASE, mmap_mode='r'); Y = np.load(D + 'valid_y.npy', mmap_mode='r'); X = np.load(D + 'valid_x.npy', mmap_mode='r'); KS = [4, 16, 64, 256]
QN = ['amp0', 'amp1', 'sl0', 'sl1', 'b0', 'b1', 'mdy', 'mady', 'magr', 'runr', 'me0', 'me1', 'n']; G = np.full((len(seq), len(KS) * len(QN)), np.nan, np.float32); names = [f'lq{K}_{q}' for K in KS for q in QN]
for s in np.unique(seq):
    i = np.flatnonzero(seq == s); t = row[i].astype(np.int64); yy = np.clip(np.asarray(Y[s]).astype(np.float64), -2, 2); pp = np.clip(np.asarray(P[s]).astype(np.float64), -2, 2); yy[:99] = 0; pp[:99] = 0
    ev = np.asarray(X[s][:, 110]).astype(np.float32) < -5; c = np.cumsum(ev)
    w = np.abs(yy); dy = yy[:, 0] - yy[:, 1]; ady = np.abs(dy); agr = np.sign(dy) * np.sign(pp[:, 0] - pp[:, 1]) * ady; run = (yy.max(1) > 1e-6).astype(np.float64); e = yy - pp
    q = np.stack([w[:, 0], w[:, 1], w[:, 0] * yy[:, 0] * pp[:, 0], w[:, 1] * yy[:, 1] * pp[:, 1], w[:, 0] * pp[:, 0] ** 2, w[:, 1] * pp[:, 1] ** 2, w[:, 0] * e[:, 0], w[:, 1] * e[:, 1], dy, ady, agr, run, e[:, 0], e[:, 1], (np.arange(len(dy)) >= 99).astype(np.float64)], 1)
    S = np.concatenate([np.zeros((1, q.shape[1])), np.cumsum(q, 0)], 0)
    for k, K in enumerate(KS):
        hi = np.searchsorted(c, c[t] - K, side='right'); lo = np.searchsorted(c, c[t] - 4 * K, side='right'); Z = S[hi] - S[lo]; n = Z[:, 14]; ok = n >= 8; n1 = np.maximum(n, 1); eps = 1e-9
        f = np.stack([Z[:, 0] / n1, Z[:, 1] / n1, Z[:, 2] / (Z[:, 4] + eps), Z[:, 3] / (Z[:, 5] + eps), Z[:, 6] / (Z[:, 0] + eps), Z[:, 7] / (Z[:, 1] + eps), Z[:, 8] / n1, Z[:, 9] / n1, Z[:, 10] / (Z[:, 9] + eps), Z[:, 11] / n1, Z[:, 12] / n1, Z[:, 13] / n1, np.log1p(n)], 1)
        f[~ok] = np.nan; G[i, k * len(QN):(k + 1) * len(QN)] = np.clip(f, -50, 50)
np.savez(f'/dev/shm/lvl/r{REG + 20}.npz', seq=seq, row=row, F=np.concatenate([F, G], 1), y=y, names=np.array(FN + names))
print('written', f'/dev/shm/lvl/r{REG + 20}.npz', G.shape, 'nan share', float(np.isnan(G).mean()))
