"""Large-tick V2 score per sub-market cluster (data/lt_cluster_valid.npy: c0/c1/c2) for cached models: is a large-tick gain period-specific (c1)?"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); C = np.load(D + 'lt_cluster_valid.npy'); big = v2[np.abs(U[v2] - 0.657) < 0.03]
def wp(ids, P):
    ys, ps, ws = [], [], []
    for i in ids:
        m = VM[i] * (np.arange(L) >= 99); k = m > 0; ys.append(np.asarray(VY[i], np.float32)[k]); ps.append(P[i][k]); ws.append(m[k])
    y, p, w = map(np.concatenate, (ys, ps, ws)); o = []
    for t in range(2):
        yy = np.clip(y[:, t], -2, 2); pp = np.clip(p[:, t], -2, 2); ww = np.abs(yy) * w; s = ww.sum(); my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
groups = [('all', big)] + [(f'c{g}', big[C[big] == g]) for g in range(3)] + [('no c1', big[C[big] != 1])]
for spec in sys.argv[1:]:
    ns = spec.split('+'); P = sum(np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in ns) / len(ns)
    print(f'{spec[:40]:40s} ' + ' | '.join(f'{g} {wp(ids, P):.4f}' for g, ids in groups), flush=True)
