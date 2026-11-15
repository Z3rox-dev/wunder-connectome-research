"""Held-out V2 score of a ROUTED proxy: python plots/routed_v2.py A1,A2,... B1,B2,...  (A = small-tick set averaged, B = large-tick set averaged; caches /dev/shm/q_*)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
def wp(ids, P):
    ys, ps, ws = [], [], []
    for i in ids:
        m = VM[i] * (np.arange(L) >= 99); k = m > 0; ys.append(np.asarray(VY[i], np.float32)[k]); ps.append(P[i][k]); ws.append(m[k])
    y, p, w = map(np.concatenate, (ys, ps, ws)); o = []
    for t in range(2):
        yy = np.clip(y[:, t], -2, 2); pp = np.clip(p[:, t], -2, 2); ww = np.abs(yy) * w; s = ww.sum(); my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
ld = lambda names: sum(np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in names) / len(names)
for spec in sys.argv[1:]:
    a, b = spec.split('/'); A, B = ld(a.split(',')), ld(b.split(','))
    P = np.where((reg == 3)[:, None, None], B, A); G = [v2] + [v2[reg[v2] == g] for g in range(4)]; q = [wp(g, P) for g in G]
    print(f'A[{a}] B[{b}]  V2 all {q[0]:.5f} | r0 {q[1]:.4f} r1 {q[2]:.4f} r2 {q[3]:.4f} r3 {q[4]:.4f}', flush=True)
