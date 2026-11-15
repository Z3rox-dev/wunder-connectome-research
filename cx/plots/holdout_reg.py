"""Train-HOLDOUT (older period, predicted-mask weights) score per tick regime from eval_mix caches (/dev/shm/q_*.npz 'h'): python plots/holdout_reg.py M1 [M2 ...]"""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); from common import *
_, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = splits()['hold']
U = np.load(D + 'train_unit.npy')[idh]; reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
yh = np.asarray(Y[idh]); wh = np.asarray(PM[idh]).astype(np.float32)
print('holdout seqs per regime', np.bincount(reg, minlength=4))
for n in sys.argv[1:]:
    f = f'/dev/shm/q_{n}.npz'
    if not os.path.exists(f): print(n, 'no cache'); continue
    h = np.load(f)['h'].astype(np.float32); r = [score(yh[reg == g], h[reg == g], wh[reg == g])[0] for g in range(4)]
    print(f'{n:14s} holdout all {score(yh, h, wh)[0]:.4f} | r0 {r[0]:.4f} r1 {r[1]:.4f} r2 {r[2]:.4f} r3 {r[3]:.4f}', flush=True)
