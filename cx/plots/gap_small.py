"""Small-tick generalisation gap of proxies trained on train + V1: score on V1 (seen) vs V2 (unseen) per small regime + train-holdout. args: RECIPE:s1,s2 ..."""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); S = splits()
UV = np.load(D + 'valid_unit.npy'); rg = np.argmin(np.abs(UV[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
_, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = S['hold']; UT = np.load(D + 'train_unit.npy')[idh]
rh = np.argmin(np.abs(UT[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1); yh = np.asarray(Y[idh]); wh = np.asarray(PM[idh]).astype(np.float32)
def sc(ids, P): return score(np.asarray(VY[ids]), P[ids], VM[ids] * (np.arange(L) >= 99))[0]
for spec in sys.argv[1:]:
    rec, seeds = spec.split(':'); out = []
    for s in seeds.split(','):
        f = f'/dev/shm/q_{rec}_s{s}.npz'
        if not os.path.exists(f): continue
        z = np.load(f); v = z['v'].astype(np.float32); h = z['h'].astype(np.float32)
        out.append([sc(S['v1'][rg[S['v1']] == 0], v), sc(S['v2'][rg[S['v2']] == 0], v), score(yh[rh == 0], h[rh == 0], wh[rh == 0])[0],
                    sc(S['v1'][rg[S['v1']] < 3], v), sc(S['v2'][rg[S['v2']] < 3], v), score(yh[rh < 3], h[rh < 3], wh[rh < 3])[0]])
    if out: o = np.array(out).mean(0); print(f'{rec:8s} (n={len(out)}) tick.125 V1 {o[0]:.4f} V2 {o[1]:.4f} gap {o[0]-o[1]:+.4f} hold {o[2]:.4f} | all small V1 {o[3]:.4f} V2 {o[4]:.4f} gap {o[3]-o[4]:+.4f} hold {o[5]:.4f}', flush=True)
