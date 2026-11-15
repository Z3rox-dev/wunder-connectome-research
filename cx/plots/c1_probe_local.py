"""Local expected effect of the c1 probe on V2: routed predictions (A = small-tick model pair, B = large-tick model pair); probe = zero the
predictions of large-tick c1 sequences from row 2000. usage: python plots/c1_probe_local.py A1+A2 B1+B2"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); big = np.abs(U - 0.657) < 0.03; C = np.load(D + 'lt_cluster_valid.npy')
ld = lambda spec: sum(np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in spec.split('+')) / len(spec.split('+'))
PA, PB = ld(sys.argv[1]), ld(sys.argv[2])
def score(probe):
    ys, ps, ws = [], [], []
    for i in v2:
        p = (PB if big[i] else PA)[i].copy()
        if probe and big[i] and C[i] == 1: p[2000:] = 0.0
        m = VM[i] * (np.arange(L) >= 99); k = m > 0; ys.append(np.asarray(VY[i], np.float32)[k]); ps.append(p[k]); ws.append(m[k])
    y, p, w = map(np.concatenate, (ys, ps, ws)); o = []
    for t in range(2):
        yy = np.clip(y[:, t], -2, 2); pp = np.clip(p[:, t], -2, 2); ww = np.abs(yy) * w; s = ww.sum(); my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
a, b = score(False), score(True); print(f'routed V2 {a:.4f} | probe (c1 zeroed from row 2000) {b:.4f} | drop {a - b:.4f}')
