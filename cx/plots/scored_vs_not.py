"""Observatory follow-up: is the model worse on UNSCORED rows (where the eye sees big gaps)? + where the scored error comes from."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
def load(n): return np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32)
P = np.where((reg == 3)[:, None, None], (load('VAlx_s96') + load('VAlx_s197')) / 2, (load('VAkr_s96') + load('VAkr_s197')) / 2)
S = {k: [] for k in ('y', 'p', 'm', 'r')}
for i in v2[::2]:
    y = np.asarray(VY[i], np.float32)[99:]; S['y'].append(y); S['p'].append(P[i][99:]); S['m'].append(VM[i][99:]); S['r'].append(np.full(len(y), reg[i]))
y, p, m, r = (np.concatenate(S[k]) for k in ('y', 'p', 'm', 'r'))
def corr(k):
    o = []
    for t in range(2):
        yy = np.clip(y[k, t], -2, 2); pp = np.clip(p[k, t], -2, 2); ww = np.abs(yy); s = ww.sum(); my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
sc = m > 0
print(f'scored share of rows {sc.mean():.3f}')
for g in range(4): print(f'reg{g}: corr on SCORED rows {corr(sc & (r == g)):.3f}   on UNSCORED rows {corr(~sc & (r == g)):.3f}')
print(f'all : scored {corr(sc):.3f}  unscored {corr(~sc):.3f}')
yy = np.clip(y[sc], -2, 2); pp = np.clip(p[sc], -2, 2); ww = np.abs(yy); e = ww * (yy - pp) ** 2
for lo, hi in ((0, .5), (.5, 1), (1, 2), (2, 9)):
    k = (np.abs(y[sc]) >= lo) & (np.abs(y[sc]) < hi); print(f'scored |y| in [{lo},{hi}): rows {k.mean():.3f}  share of weighted sq error {e[k].sum() / e.sum():.3f}  mean |p-y| {np.abs(pp - yy)[k].mean():.3f}')
