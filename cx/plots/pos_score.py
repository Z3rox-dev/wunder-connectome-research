"""Score by position in the sequence (cold-start cost?) on V2, routed proxy."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
def load(n): return np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32)
P = np.where((reg == 3)[:, None, None], (load('VAlx_s96') + load('VAlx_s197')) / 2, (load('VAkr_s96') + load('VAkr_s197')) / 2)
Y, Pp, R, S = [], [], [], []
for i in v2:
    k = (VM[i] * (np.arange(L) >= 99)) > 0; Y.append(np.clip(np.asarray(VY[i], np.float32)[k], -2, 2)); Pp.append(np.clip(P[i][k], -2, 2)); R.append(np.full(k.sum(), reg[i])); S.append(np.arange(L)[k])
y, p, r, s = (np.concatenate(a) for a in (Y, Pp, R, S))
def sc(k):
    o = []
    for t in range(2):
        yy, qq = y[k, t], p[k, t]; w = np.abs(yy); sw = w.sum(); my, mq = (w * yy).sum() / sw, (w * qq).sum() / sw
        o.append((w * (yy - my) * (qq - mq)).sum() / np.sqrt((w * (yy - my) ** 2).sum() * (w * (qq - mq) ** 2).sum()))
    return np.mean(o)
bins = [(99, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 14000), (14000, 20000)]
print('rows        small-tick  large-tick  all   (weight share)')
for a, b in bins:
    k = (s >= a) & (s < b)
    print(f'{a:>5}-{b:<6} {sc(k & (r < 3)):.4f}     {sc(k & (r == 3)):.4f}     {sc(k):.4f}  ({np.abs(y[k]).sum() / np.abs(y).sum():.3f})')
