"""TRAIN-ONLY judge: for models trained WITHOUT any valid data, the whole valid set is a new period (like the test). Large-tick score on all valid (V1+V2)
per sub-market + holdout. args: RECIPE:s1,s2,... (cached q_ names)."""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32)
ltv = np.load(D + 'lt_cluster_valid.npy'); big = np.where(ltv >= 0)[0]; cv = ltv[big]
y = np.asarray(VY[big]); m = VM[big] * (np.arange(L) >= 99)
_, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = splits()['hold']; bh = np.abs(np.load(D + 'train_unit.npy')[idh] - 0.657) < 0.03
yh = np.asarray(Y[idh])[bh]; wh = np.asarray(PM[idh]).astype(np.float32)[bh]
print('valid large-tick seqs', len(big), 'per cluster', [int((cv == c).sum()) for c in range(3)])
for spec in sys.argv[1:]:
    rec, seeds = spec.split(':'); rows = []
    for s in seeds.split(','):
        f = f'/dev/shm/q_{rec}_s{s}.npz'
        if not os.path.exists(f): continue
        z = np.load(f); v = z['v'].astype(np.float32)[big]
        rows.append([score(y, v, m)[0]] + [score(y[cv == c], v[cv == c], m[cv == c])[0] for c in range(3)] + [score(yh, z['h'].astype(np.float32)[bh], wh)[0]])
    if rows:
        r = np.array(rows); mu = r.mean(0)
        print(f'{rec:8s} n={len(rows)} ALL-VALID large {mu[0]:.4f} (seeds {" ".join(f"{v:.4f}" for v in r[:, 0])}) | c0 {mu[1]:.4f} c1 {mu[2]:.4f} c2 {mu[3]:.4f} | holdout {mu[4]:.4f}', flush=True)
