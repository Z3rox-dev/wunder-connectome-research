"""V2 score (overall, small-tick regimes, large tick) of models relative to a reference (recency proxy analysis)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); sp = splits(); v2 = sp['v2']
U = np.load(D + 'valid_unit.npy'); UN = np.array([0.125, 0.241, 0.469, 0.657]); reg = np.argmin(np.abs(U[:, None] - UN[None]), 1)
def wp(ids, P):
    ys, ps, ws = [], [], []
    for i in ids:
        m = VM[i] * (np.arange(L) >= 99); k = m > 0; ys.append(np.asarray(VY[i], np.float32)[k]); ps.append(P[i][k]); ws.append(m[k])
    y, p, w = map(np.concatenate, (ys, ps, ws)); o = []
    for t in range(2):
        yy = np.clip(y[:, t], -2, 2); pp = np.clip(p[:, t], -2, 2); ww = np.abs(yy) * w; s = ww.sum(); my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
ref = sys.argv[1]; R = np.load(f'/dev/shm/q_{ref}.npz')['v'].astype(np.float32); G = [v2, v2[reg[v2] < 3], v2[reg[v2] == 3]]
r = [wp(g, R) for g in G]; print(f'{ref:22s} V2 all {r[0]:.4f} small {r[1]:.4f} large {r[2]:.4f}')
for n in sys.argv[2:]:
    P = np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32); q = [wp(g, P) for g in G]
    print(f'{n:22s} V2 all {q[0] - r[0]:+.4f} small {q[1] - r[1]:+.4f} large {q[2] - r[2]:+.4f}')
