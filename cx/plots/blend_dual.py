"""Large-tick blends of the small-tick set A and the large set B: per sub-market on V2 and train-holdout. args: A1,A2 B1,B2 (cached q_ names)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
ltv = np.load(D + 'lt_cluster_valid.npy'); ltt = np.load(D + 'lt_cluster_train.npy'); _, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = splits()['hold']
cv = ltv[v2]; ch = ltt[idh]; yv = np.asarray(VY[v2]); mv = VM[v2] * (np.arange(L) >= 99); yh = np.asarray(Y[idh]); wh = np.asarray(PM[idh]).astype(np.float32)
ld = lambda s: [np.load(f'/dev/shm/q_{n}.npz') for n in s.split(',')]
ZA, ZB = ld(sys.argv[1]), ld(sys.argv[2])
Av = sum(z['v'].astype(np.float32) for z in ZA)[v2] / len(ZA); Ah = sum(z['h'].astype(np.float32) for z in ZA) / len(ZA)
Bv = sum(z['v'].astype(np.float32) for z in ZB)[v2] / len(ZB); Bh = sum(z['h'].astype(np.float32) for z in ZB) / len(ZB)
big_v = cv >= 0; big_h = ch >= 0
for a in (0.0, 0.25, 0.5, 0.75, 1.0):
    v = a * Av + (1 - a) * Bv; h = a * Ah + (1 - a) * Bh
    rv = [score(yv[cv == c], v[cv == c], mv[cv == c])[0] for c in range(3)]; rh = [score(yh[ch == c], h[ch == c], wh[ch == c])[0] for c in range(3)]
    tv = score(yv[big_v], v[big_v], mv[big_v])[0]; th = score(yh[big_h], h[big_h], wh[big_h])[0]
    print(f'weight A {a:.2f}: V2 all {tv:.4f} (c0 {rv[0]:.4f} c1 {rv[1]:.4f} c2 {rv[2]:.4f}) | holdout all {th:.4f} (c0 {rh[0]:.4f} c1 {rh[1]:.4f} c2 {rh[2]:.4f})', flush=True)
