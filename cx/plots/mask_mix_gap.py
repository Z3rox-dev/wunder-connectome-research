"""How much 'unscored-like' density f in the test mask (weights m + f*(1-m)) would explain the constant site gap (valid - .030)?
Scores a train-only ensemble (pseudo-future: all valid) under mixtures; per regime too. python plots/mask_mix_gap.py q1.npz,q2.npz [v2]"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
ids = splits()['v2'] if sys.argv[2:] == ['v2'] else np.arange(len(U)); U, reg = U[ids], reg[ids]
y = np.asarray(VY[ids])[:, 99:].astype(np.float32); m = np.asarray(VM[ids])[:, 99:].astype(np.float32)
p = sum(np.load(f)['v'][ids][:, 99:].astype(np.float32) for f in sys.argv[1].split(',')) / len(sys.argv[1].split(','))
def wp(w, sel):
    o = []
    for t in range(2):
        yy = np.clip(y[sel][..., t], -2, 2).ravel(); pp = np.clip(p[sel][..., t], -2, 2).ravel(); ww = (np.abs(yy) * w[sel].ravel()).astype(np.float64); s = ww.sum()
        my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s; o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
SEL = [('ALL', np.ones(len(U), bool))] + [(f'r{g}', reg == g) for g in range(4)]
for f in [0, .005, .01, .02, .03, .05, .1, .2, 1.0]:
    w = m + f * (1 - m); print(f'f {f:5.3f}  ' + ' '.join(f'{s} {wp(w, sel):.4f}' for s, sel in SEL), flush=True)
