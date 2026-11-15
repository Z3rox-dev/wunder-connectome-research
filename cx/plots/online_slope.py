"""UPPER BOUND of per-sequence online amplitude calibration: p'_t = b_t * p_t, b_t = causal slope of y on p within the sequence
using labels of rows < t - delay (ALL rows >= 99, weights |y|), shrunk to 1 with strength lam. True labels (upper bound). V2, routed proxy."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
def load(n): return np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32)
P = np.where((reg == 3)[:, None, None], (load('VAlx_s96') + load('VAlx_s197')) / 2, (load('VAkr_s96') + load('VAkr_s197')) / 2)
def score(Q):
    o = []
    for t in range(2):
        ys, qs = [], []
        for i in v2:
            k = (VM[i] * (np.arange(L) >= 99)) > 0; ys.append(np.clip(np.asarray(VY[i, :, t], np.float32)[k], -2, 2)); qs.append(np.clip(Q[i][k, t], -2, 2))
        y, q = np.concatenate(ys), np.concatenate(qs); w = np.abs(y); s = w.sum(); my, mq = (w * y).sum() / s, (w * q).sum() / s
        o.append((w * (y - my) * (q - mq)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (q - mq) ** 2).sum()))
    return np.mean(o)
base = score(P); print(f'base {base:.5f}', flush=True)
for delay in (200, 1000, 3000):
    for lam in (3000.0, 10000.0, 30000.0):
        Q = P.copy()
        for i in v2:
            y = np.clip(np.asarray(VY[i], np.float32), -2, 2); p = np.clip(P[i], -2, 2); w = np.abs(y) * VM[i][:, None]; w[:99] = 0
            spy = np.cumsum(w * p * y, 0); spp = np.cumsum(w * p * p, 0)
            spy = np.r_[np.zeros((delay, 2)), spy[:-delay]]; spp = np.r_[np.zeros((delay, 2)), spp[:-delay]]
            b = (spy + lam) / (spp + lam); Q[i] = P[i] * np.clip(b, 0.3, 3)
        print(f'delay {delay:5d} lam {lam:6.0f}: {score(Q) - base:+.5f}', flush=True)
