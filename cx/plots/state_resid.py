"""Does the model miss something tied to the exact discrete book state?  Key = exact i0 price vector (22 price-like values,
few distinct values per regime).  Fit the mean weighted residual per key on V1, apply as a correction on V2."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); sp = splits()
P = np.load('/dev/shm/q_ENS_HIER3.npz')['v']
def rows(ids):
    K, y, p, w = [], [], [], []
    for i in ids:
        x = np.asarray(VX[i], np.float32); m = VM[i] * (np.arange(L) >= 99); s = m > 0.05
        k = np.round(x[s][:, :22] * 1000).astype(np.int64); h = (k * np.arange(1, 23)[None] * 1000003).sum(1) ^ (k[:, 0] * 7919)
        K.append(h); y.append(np.clip(np.asarray(VY[i], np.float32)[s], -2, 2)); p.append(np.clip(P[i][s].astype(np.float32), -2, 2)); w.append(m[s])
    return np.concatenate(K), np.concatenate(y), np.concatenate(p), np.concatenate(w)
K1, y1, p1, w1 = rows(sp['v1']); K2, y2, p2, w2 = rows(sp['v2'])
print(f'distinct keys V1 {len(np.unique(K1))}, V2 {len(np.unique(K2))}, V2 rows with a key seen in V1: {np.isin(K2, K1).mean():.3f}')
def score(y, p, w):
    o = []
    for t in range(2):
        ww = np.abs(y[:, t]) * w; my = (ww * y[:, t]).sum() / ww.sum(); mp = (ww * p[:, t]).sum() / ww.sum()
        o.append((ww * (y[:, t] - my) * (p[:, t] - mp)).sum() / np.sqrt((ww * (y[:, t] - my) ** 2).sum() * (ww * (p[:, t] - mp) ** 2).sum()))
    return np.mean(o)
base = score(y2, p2, w2); print(f'V2 base {base:.5f}')
uk, inv = np.unique(K1, return_inverse=True)
for shrink in (50, 200, 1000):
    q = p2.copy()
    for t in range(2):
        ww = np.abs(y1[:, t]) * w1; r = (y1[:, t] - p1[:, t])
        num = np.bincount(inv, ww * r, len(uk)); den = np.bincount(inv, ww, len(uk))
        corr = num / (den + shrink * np.median(ww[ww > 0]))
        j = np.searchsorted(uk, K2); j = np.clip(j, 0, len(uk) - 1); ok = uk[j] == K2
        q[ok, t] += corr[j[ok]]
    print(f'shrink {shrink:5d}: V2 with per-state correction {score(y2, q, w2):.5f} ({score(y2, q, w2) - base:+.5f})')
