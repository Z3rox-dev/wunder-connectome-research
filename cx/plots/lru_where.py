"""Large-tick V2 score by 'rows since last i0 quote change' bucket for two models (where does the LRU gain come from?)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VX = np.load(D + 'valid_x.npy', mmap_mode='r'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32)
v2 = splits()['v2']; U = np.load(D + 'valid_unit.npy'); ids = v2[np.abs(U[v2] - 0.657) < 0.03]
names = sys.argv[1:]; P = {n: np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in names}
ys, ws, ag, ps = [], [], [], {n: [] for n in names}
for i in ids:
    m = VM[i] * (np.arange(L) >= 99); k = m > 0
    ev = np.asarray(VX[i][:, 110], np.float32) < -5; last = np.maximum.accumulate(np.where(ev, np.arange(L), 0)); age = np.arange(L) - last
    y = np.clip(np.asarray(VY[i], np.float32)[k], -2, 2); ys.append(y); ws.append(np.abs(y)); ag.append(age[k])
    for n in names: ps[n].append(np.clip(P[n][i][k], -2, 2))
y = np.concatenate(ys); w = np.concatenate(ws); age = np.concatenate(ag); Q = {n: np.concatenate(ps[n]) for n in names}
def wp(sel, p):
    o = []
    for t in range(2):
        ww = w[sel, t]; yy = y[sel, t]; pp = p[sel, t]; s = ww.sum(); my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
for lo, hi in ((0, 2), (2, 10), (10, 50), (50, 200), (200, 10 ** 6)):
    sel = (age >= lo) & (age < hi); print(f'age {lo:>4}-{hi:<7} weight {w[sel].sum() / w.sum():.3f} | ' + ' | '.join(f'{n} {wp(sel, Q[n]):.4f}' for n in names), flush=True)
print('all              | ' + ' | '.join(f'{n} {wp(np.ones_like(age, bool), Q[n]):.4f}' for n in names))
