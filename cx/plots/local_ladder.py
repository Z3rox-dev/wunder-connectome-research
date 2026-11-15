"""Local improvement ladder on V2 (clean), 2-model averages (seeds 96+197), overall and per tick regime."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
def ld(n): return np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32)
def pair(n): return (ld(n + '_s96') + ld(n + '_s197')) / 2
def route(a, b): return np.where((reg == 3)[:, None, None], pair(b), pair(a))
def wp(ids, P):
    ys, ps, ws = [], [], []
    for i in ids:
        m = VM[i] * (np.arange(L) >= 99); k = m > 0; ys.append(np.asarray(VY[i], np.float32)[k]); ps.append(P[i][k]); ws.append(m[k])
    y, p, w = map(np.concatenate, (ys, ps, ws)); o = []
    for t in range(2):
        yy = np.clip(y[:, t], -2, 2); pp = np.clip(p[:, t], -2, 2); ww = np.abs(yy) * w; s = ww.sum(); my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
G = [v2] + [v2[reg[v2] == g] for g in range(4)]
steps = [('train only (U23 recipe)', pair('T12H')), ('+ recency (V1 x3)', pair('VA')), ('+ KD per regime', pair('VAkr')),
         ('+ routed large set (long memory)', route('VAkr', 'VAlx')), ('+ large-tick teacher', route('VAkr', 'VAlxG'))]
prev = None
for nm, P in steps:
    r = [wp(g, P) for g in G]
    print(f'{nm:34s} all {r[0]:.4f} | t.125 {r[1]:.4f} t.241 {r[2]:.4f} t.469 {r[3]:.4f} large {r[4]:.4f}' + ('' if prev is None else f'   step {r[0] - prev:+.4f}'))
    prev = r[0]
