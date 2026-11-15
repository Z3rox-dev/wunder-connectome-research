"""V2 score by position in the sequence (cold start) per regime group for cached models."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); big = np.abs(U - 0.657) < 0.03
B = [(99, 500), (500, 2000), (2000, 5000), (5000, 20000)]
def wp(ids, P, lo, hi):
    ys, ps, ws = [], [], []
    for i in ids:
        m = VM[i].copy(); m[:lo] = 0; m[hi:] = 0; k = m > 0; ys.append(np.asarray(VY[i], np.float32)[k]); ps.append(P[i][k]); ws.append(m[k])
    y, p, w = map(np.concatenate, (ys, ps, ws)); o = []
    for t in range(2):
        yy = np.clip(y[:, t], -2, 2); pp = np.clip(p[:, t], -2, 2); ww = np.abs(yy) * w; s = ww.sum(); my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o), w.sum()
for spec in sys.argv[1:]:
    ns = spec.split('+'); P = sum(np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in ns) / len(ns)
    for name, ids in (('small', v2[~big[v2]]), ('large', v2[big[v2]])):
        r = [wp(ids, P, lo, hi) for lo, hi in B]; W = sum(x[1] for x in r)
        print(f'{spec[:30]:30s} {name}: ' + ' | '.join(f'{lo}-{hi} {sc:.4f} (w {wt / W:.2f})' for (lo, hi), (sc, wt) in zip(B, r)), flush=True)
