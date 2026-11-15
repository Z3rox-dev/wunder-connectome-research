"""Sensitivity of the pooled metric to the relative scale of the large-tick (B side) predictions, on valid (train-only ensemble),
and under a simulated test where the large-tick predictions are less correlated (noise added to reach a lower r3 score).
python plots/side_scale.py q1.npz,q2.npz"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
y = np.asarray(VY)[:, 99:].astype(np.float32); m = np.asarray(VM)[:, 99:].astype(bool)
P = sum(np.load(f)['v'][:, 99:].astype(np.float32) for f in sys.argv[1].split(',')) / len(sys.argv[1].split(','))
R = np.repeat(reg[:, None], y.shape[1], 1)[m]; Y = np.clip(y[m], -2, 2); P0 = P[m]
def wp(p):
    o = []
    for t in range(2):
        yy, pp = Y[:, t], np.clip(p[:, t], -2, 2); w = np.abs(yy).astype(np.float64); s = w.sum(); my, mp = (w * yy).sum() / s, (w * pp).sum() / s
        o.append((w * (yy - my) * (pp - mp)).sum() / np.sqrt((w * (yy - my) ** 2).sum() * (w * (pp - mp) ** 2).sum()))
    return np.mean(o)
rng = np.random.RandomState(0); big = R == 3
for noise in [0, .3, .5]:
    p = P0.copy(); p[big] += noise * rng.randn(big.sum(), 2) * P0[big].std(0)
    r3 = wp(np.where(big[:, None], p, 0) + 0) if False else None
    line = ' '.join(f'k{k:.2f} {wp(np.where(big[:, None], p * k, p)):.4f}' for k in [.6, .7, .8, .9, 1.0, 1.1, 1.2])
    print(f'B-side noise {noise}: {line}', flush=True)
line = ' '.join(f'k{k:.2f} {wp(np.where(big[:, None], P0, P0 * k)):.4f}' for k in [.8, .9, 1.0, 1.1, 1.2]); print(f'A-side scale: {line}')
