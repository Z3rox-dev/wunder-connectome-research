"""Dual-period check of large-tick (B) recipes: V2 (recent) and train-holdout (old period) large-tick score per cached model: python plots/dual_check.py M1 M2 ..."""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
UV = np.load(D + 'valid_unit.npy'); big2 = v2[np.abs(UV[v2] - 0.657) < 0.03]
_, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = splits()['hold']; UT = np.load(D + 'train_unit.npy')[idh]; bh = np.abs(UT - 0.657) < 0.03
yh = np.asarray(Y[idh])[bh]; wh = np.asarray(PM[idh]).astype(np.float32)[bh]; yv = np.asarray(VY[big2]); mv = VM[big2] * (np.arange(L) >= 99)
for n in sys.argv[1:]:
    f = f'/dev/shm/q_{n}.npz'
    if not os.path.exists(f): continue
    z = np.load(f)
    if 'h' not in z.files: continue
    print(f'{n:16s} V2 {score(yv, z["v"].astype(np.float32)[big2], mv)[0]:.4f} | holdout {score(yh, z["h"].astype(np.float32)[bh], wh)[0]:.4f}', flush=True)
