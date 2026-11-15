"""Residual correlation between label-member families per tick regime on V2 scored rows (weighted by |y|):
corr(y - p_a, y - p_b). Lower = more diverse errors = more ensemble gain."""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
names = sys.argv[1:]; P = {n: np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in names}
for g in range(4):
    ids = v2[reg[v2] == g]; ys = []; ws = []; ps = {n: [] for n in names}
    for i in ids:
        m = VM[i] * (np.arange(L) >= 99); k = m > 0; y = np.clip(np.asarray(VY[i], np.float32)[k], -2, 2); ys.append(y); ws.append(np.abs(y) * m[k][:, None])
        for n in names: ps[n].append(np.clip(P[n][i][k], -2, 2))
    y = np.concatenate(ys); w = np.concatenate(ws); R = {n: (y - np.concatenate(ps[n])) for n in names}
    def wc(a, b):
        out = []
        for t in range(2):
            ww = w[:, t]; s = ww.sum(); aa = a[:, t] - (ww * a[:, t]).sum() / s; bb = b[:, t] - (ww * b[:, t]).sum() / s
            out.append((ww * aa * bb).sum() / np.sqrt((ww * aa * aa).sum() * (ww * bb * bb).sum()))
        return np.mean(out)
    print(f'regime {g}: ' + ' | '.join(f'{a[:10]}~{b[:10]} {wc(R[a], R[b]):.4f}' for i, a in enumerate(names) for b in names[i + 1:]), flush=True)
