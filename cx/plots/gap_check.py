"""Generalisation gap of large-tick (B) proxies trained on train + V1: large-tick score on V1 (seen in training) vs V2 (never seen) vs train-holdout.
Recipes are averaged over the seeds given: python plots/gap_check.py RECIPE:s1,s2,... ..."""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); S = splits()
UV = np.load(D + 'valid_unit.npy'); big = lambda ids: ids[np.abs(UV[ids] - 0.657) < 0.03]; b1, b2 = big(S['v1']), big(S['v2'])
_, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = S['hold']; bh = np.abs(np.load(D + 'train_unit.npy')[idh] - 0.657) < 0.03
yh = np.asarray(Y[idh])[bh]; wh = np.asarray(PM[idh]).astype(np.float32)[bh]
def sc(ids, P): return score(np.asarray(VY[ids]), P[ids], VM[ids] * (np.arange(L) >= 99))[0]
for spec in sys.argv[1:]:
    rec, seeds = spec.split(':'); r = []
    for s in seeds.split(','):
        f = f'/dev/shm/q_{rec}_s{s}.npz'
        if not os.path.exists(f): continue
        z = np.load(f); v = z['v'].astype(np.float32); r.append((sc(b1, v), sc(b2, v), score(yh, z['h'].astype(np.float32)[bh], wh)[0]))
    if r: r = np.array(r).mean(0); print(f'{rec:8s} (n={len(seeds.split(","))}) V1 seen {r[0]:.4f} | V2 unseen {r[1]:.4f} | gap V1-V2 {r[0] - r[1]:+.4f} | holdout {r[2]:.4f}', flush=True)
