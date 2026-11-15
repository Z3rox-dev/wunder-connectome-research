"""TRAIN-ONLY transfer judge, all regimes: for models trained WITHOUT valid, score on ALL valid (new period) per tick regime, plus holdout (old period).
python plots/allvalid.py M1 [M2+M3 ...] (cached q_ names; '+' averages)."""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32) * (np.arange(L) >= 99)
y = np.asarray(VY[:]).astype(np.float32); reg = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
_, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = splits()['hold']
yh = np.asarray(Y[idh]).astype(np.float32); wh = np.asarray(PM[idh]).astype(np.float32) * (np.arange(L) >= 99)
for spec in sys.argv[1:]:
    fs = [f'/dev/shm/q_{n}.npz' for n in spec.split('+')]
    if not all(os.path.exists(f) for f in fs): print(spec, '(missing cache)'); continue
    zs = [np.load(f) for f in fs]; v = sum(z['v'].astype(np.float32) for z in zs) / len(zs); h = sum(z['h'].astype(np.float32) for z in zs) / len(zs)
    r = [score(y[reg == g], v[reg == g], VM[reg == g])[0] for g in range(4)]
    print(f'{spec:34s} ALL-VALID {score(y, v, VM)[0]:.4f} | r0 {r[0]:.4f} r1 {r[1]:.4f} r2 {r[2]:.4f} r3 {r[3]:.4f} | holdout {score(yh, h, wh)[0]:.4f}', flush=True)
