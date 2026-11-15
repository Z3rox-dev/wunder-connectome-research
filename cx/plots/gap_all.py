"""Per-model large-tick V1(seen)/V2(unseen)/holdout for every cached q_ model whose name looks like a proxy (prints one line per model)."""
import numpy as np, sys, os, glob
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); S = splits()
UV = np.load(D + 'valid_unit.npy'); big = lambda ids: ids[np.abs(UV[ids] - 0.657) < 0.03]; b1, b2 = big(S['v1']), big(S['v2'])
_, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = S['hold']; bh = np.abs(np.load(D + 'train_unit.npy')[idh] - 0.657) < 0.03
yh = np.asarray(Y[idh])[bh]; wh = np.asarray(PM[idh]).astype(np.float32)[bh]; y1, y2 = np.asarray(VY[b1]), np.asarray(VY[b2]); m1 = VM[b1] * (np.arange(L) >= 99); m2 = VM[b2] * (np.arange(L) >= 99)
for f in sorted(glob.glob('/dev/shm/q_*.npz')):
    n = os.path.basename(f)[2:-4]
    try:
        z = np.load(f); v = z['v'].astype(np.float32)
        if 'h' not in z.files: continue
        print(f'{n} {score(y1, v[b1], m1)[0]:.4f} {score(y2, v[b2], m2)[0]:.4f} {score(yh, z["h"].astype(np.float32)[bh], wh)[0]:.4f}', flush=True)
    except Exception as e: pass
