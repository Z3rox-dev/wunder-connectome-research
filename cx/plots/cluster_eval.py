"""V2 large-tick corr per sub-market cluster (data/lt_cluster_valid.npy) for models relative to a reference: python plots/cluster_eval.py REF M1 [M2 ...]"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
lt = np.load(D + 'lt_cluster_valid.npy'); big = v2[lt[v2] >= 0]
def wp(ids, P):
    ys, ps = [], []
    for i in ids:
        k = (VM[i] * (np.arange(L) >= 99)) > 0; ys.append(np.clip(np.asarray(VY[i], np.float32)[k], -2, 2)); ps.append(np.clip(P[i][k], -2, 2))
    y, p = np.concatenate(ys), np.concatenate(ps); o = []
    for t in range(2):
        w = np.abs(y[:, t]); s = w.sum(); my, mp = (w * y[:, t]).sum() / s, (w * p[:, t]).sum() / s
        o.append((w * (y[:, t] - my) * (p[:, t] - mp)).sum() / np.sqrt((w * (y[:, t] - my) ** 2).sum() * (w * (p[:, t] - mp) ** 2).sum()))
    return np.mean(o)
G = [big] + [big[lt[big] == c] for c in range(3)]
R = np.load(f'/dev/shm/q_{sys.argv[1]}.npz')['v'].astype(np.float32); r = [wp(g, R) for g in G]
print(f'{sys.argv[1]:16s} large {r[0]:.4f} | c0 {r[1]:.4f} c1 {r[2]:.4f} c2 {r[3]:.4f}')
for n in sys.argv[2:]:
    P = np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32); q = [wp(g, P) for g in G]
    print(f'{n:16s} large {q[0] - r[0]:+.4f} | c0 {q[1] - r[1]:+.4f} c1 {q[2] - r[2]:+.4f} c2 {q[3] - r[3]:+.4f}')
