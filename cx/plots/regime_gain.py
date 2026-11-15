"""Per-regime score of ensembles A vs B on valid and on train-holdout (global WP within each tick regime)."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); yv = np.asarray(VY[:]).astype(np.float32); sp = splits()
X, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = sp['hold']; yh = np.asarray(Y[idh]).astype(np.float32); wh = np.asarray(PM[idh]).astype(np.float32)
UV = np.load(D + 'valid_unit.npy'); UT = np.load(D + 'train_unit.npy')[idh]
def wp(y, p, m):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); out = []
    for k in range(2):
        w = np.abs(y[..., k]) * m; s = w.sum(); my, mp = (w * y[..., k]).sum() / s, (w * p[..., k]).sum() / s
        out.append((w * (y[..., k] - my) * (p[..., k] - mp)).sum() / np.sqrt((w * (y[..., k] - my) ** 2).sum() * (w * (p[..., k] - mp) ** 2).sum()))
    return float(np.mean(out))
Q = {n: np.load(f'/dev/shm/q_{n}.npz') for n in sys.argv[1:]}
base = sys.argv[1]
for tag, y, m, U, key in (('valid', yv, VM, UV, 'v'), ('holdout', yh, wh, UT, 'h')):
    print(f'== {tag}: weight share and score by regime')
    for u in (0.125, 0.241, 0.469, 0.657):
        s = np.abs(U - u) < 0.03; wsh = (np.abs(np.clip(y[s], -2, 2)) * m[s][..., None]).sum() / (np.abs(np.clip(y, -2, 2)) * m[..., None]).sum()
        sc = {n: wp(y[s], Q[n][key].astype(np.float32)[s], m[s]) for n in Q}
        print(f'  unit {u}: n {s.sum():4d} weight {wsh:.3f} | ' + ' '.join(f'{n} {sc[n]:.4f} ({sc[n] - sc[base]:+.4f})' for n in Q))
