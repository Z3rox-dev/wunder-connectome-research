"""Large-tick score of B ensembles on V2 (recent) and on the train-holdout (old period): python plots/ens_both.py B1,B2,... [B1,...]"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
UV = np.load(D + 'valid_unit.npy'); big2 = v2[np.abs(UV[v2] - 0.657) < 0.03]
_, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = splits()['hold']; UT = np.load(D + 'train_unit.npy')[idh]; bh = np.abs(UT - 0.657) < 0.03
yh = np.asarray(Y[idh])[bh]; wh = np.asarray(PM[idh]).astype(np.float32)[bh]; yv = np.asarray(VY[big2]); mv = VM[big2] * (np.arange(L) >= 99)
for spec in sys.argv[1:]:
    names = spec.split(','); zs = [np.load(f'/dev/shm/q_{n}.npz') for n in names]
    v = sum(z['v'].astype(np.float32)[big2] for z in zs) / len(zs); h = sum(z['h'].astype(np.float32)[bh] for z in zs) / len(zs)
    print(f'{spec:45s} large tick V2 {score(yv, v, mv)[0]:.4f} | holdout {score(yh, h, wh)[0]:.4f}', flush=True)
