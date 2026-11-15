"""Where must the missing points come from? For each regime: global V2 score gain if that regime's own correlation rises by +0.01 (prediction nudged toward truth)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
def load(n): return np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32)
P = np.where((reg == 3)[:, None, None], (load('VAlx_s96') + load('VAlx_s197')) / 2, (load('VAkr_s96') + load('VAkr_s197')) / 2)
Y, Pp, R = [], [], []
for i in v2:
    k = (VM[i] * (np.arange(L) >= 99)) > 0; Y.append(np.clip(np.asarray(VY[i], np.float32)[k], -2, 2)); Pp.append(np.clip(P[i][k], -2, 2)); R.append(np.full(k.sum(), reg[i]))
y, p, r = np.concatenate(Y), np.concatenate(Pp), np.concatenate(R)
def sc(q, k=None):
    o = []
    for t in range(2):
        yy, qq = (y[:, t], q[:, t]) if k is None else (y[k, t], q[k, t]); w = np.abs(yy); s = w.sum(); my, mq = (w * yy).sum() / s, (w * qq).sum() / s
        o.append((w * (yy - my) * (qq - mq)).sum() / np.sqrt((w * (yy - my) ** 2).sum() * (w * (qq - mq) ** 2).sum()))
    return np.mean(o)
base = sc(p); print(f'V2 global {base:.4f}')
for g in range(4):
    k = r == g; b = sc(p, k); wsh = np.abs(y[k]).sum() / np.abs(y).sum()
    lo, hi = 0.0, 0.5
    for _ in range(40):
        e = (lo + hi) / 2; q = p.copy(); q[k] = p[k] + e * (y[k] - p[k])
        if sc(q, k) - b < 0.01: lo = e
        else: hi = e
    print(f'reg{g}: weight share {wsh:.3f}  own corr {b:.4f}  -> +0.01 own corr gives global {sc(q) - base:+.4f}')
