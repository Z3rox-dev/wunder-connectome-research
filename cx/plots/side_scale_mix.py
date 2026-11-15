"""Optimal large-tick (B) output scale when the test regime mix lies between the valid mix (t=0) and the train mix (t=1);
site = valid - .030 puts the test at t ~ .67 (10-29). Sequence weights interpolate valid->train regime shares. python plots/side_scale_mix.py q1,q2"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
US = np.array([.125, .241, .469, .657]); rg = lambda U: np.argmin(np.abs(U[:, None] - US[None]), 1)
rv = rg(np.load(D + 'valid_unit.npy')); rt = rg(np.load(D + 'train_unit.npy'))
tm = np.bincount(rt, minlength=4) / len(rt); vm = np.bincount(rv, minlength=4) / len(rv)
y = np.asarray(VY)[:, 99:].astype(np.float32); m = np.asarray(VM)[:, 99:].astype(bool)
P = sum(np.load(f)['v'][:, 99:].astype(np.float32) for f in sys.argv[1].split(',')) / len(sys.argv[1].split(','))
S = np.repeat(np.arange(len(rv))[:, None], y.shape[1], 1)[m]; Y = np.clip(y[m], -2, 2); P0 = P[m]; big = rv[S] == 3
def wp(p, sw):
    o = []
    for t in range(2):
        yy, pp = Y[:, t], np.clip(p[:, t], -2, 2); w = np.abs(yy).astype(np.float64) * sw; s = w.sum(); my, mp = (w * yy).sum() / s, (w * pp).sum() / s
        o.append((w * (yy - my) * (pp - mp)).sum() / np.sqrt((w * (yy - my) ** 2).sum() * (w * (pp - mp) ** 2).sum()))
    return np.mean(o)
for t in [0, .5, .67, 1.0]:
    sw = (((1 - t) * vm + t * tm) / vm)[rv][S]
    print(f't {t:.2f}: ' + ' '.join(f'B x{k:.2f} {wp(np.where(big[:, None], P0 * k, P0), sw):.4f}' for k in [.8, .9, 1.0, 1.1, 1.2, 1.3]), flush=True)
