"""Large-tick score per SUB-MARKET (k=3 clusters, data/lt_cluster_*.npy) on V2 (recent) and train-holdout (old period) for models/ensembles (comma lists of cached q_ names)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
ltv = np.load(D + 'lt_cluster_valid.npy'); ltt = np.load(D + 'lt_cluster_train.npy')
_, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = splits()['hold']
cv = ltv[v2]; ch = ltt[idh]
yv = np.asarray(VY[v2]); mv = VM[v2] * (np.arange(L) >= 99); yh = np.asarray(Y[idh]); wh = np.asarray(PM[idh]).astype(np.float32)
print('V2 large seqs per cluster', [int((cv == c).sum()) for c in range(3)], '| holdout', [int((ch == c).sum()) for c in range(3)])
for spec in sys.argv[1:]:
    zs = [np.load(f'/dev/shm/q_{n}.npz') for n in spec.split(',')]; v = sum(z['v'].astype(np.float32) for z in zs)[v2] / len(zs); h = sum(z['h'].astype(np.float32) for z in zs) / len(zs)
    rv = [score(yv[cv == c], v[cv == c], mv[cv == c])[0] for c in range(3)]; rh = [score(yh[ch == c], h[ch == c], wh[ch == c])[0] for c in range(3)]
    print(f'{spec:40s} V2 c0 {rv[0]:.4f} c1 {rv[1]:.4f} c2 {rv[2]:.4f} | holdout c0 {rh[0]:.4f} c1 {rh[1]:.4f} c2 {rh[2]:.4f}', flush=True)
