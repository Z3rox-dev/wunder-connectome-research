"""Large tick: does averaging the large-set models with small-set (A) models help? V2 large-tick corr for blends of model pairs."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); big = v2[np.abs(U[v2] - 0.657) < 0.03]
def ld(n): return np.load(f'/dev/shm/q_{n}.npz')['v'][big].astype(np.float32)
Y, K = [], []
for j, i in enumerate(big):
    k = (VM[i] * (np.arange(L) >= 99)) > 0; Y.append(np.clip(np.asarray(VY[i], np.float32)[k], -2, 2)); K.append(k)
y = np.concatenate(Y)
def flat(P): return np.clip(np.concatenate([P[j][K[j]] for j in range(len(big))]), -2, 2)
def wp(p):
    o = []
    for t in range(2):
        w = np.abs(y[:, t]); s = w.sum(); my, mp = (w * y[:, t]).sum() / s, (w * p[:, t]).sum() / s
        o.append((w * (y[:, t] - my) * (p[:, t] - mp)).sum() / np.sqrt((w * (y[:, t] - my) ** 2).sum() * (w * (p[:, t] - mp) ** 2).sum()))
    return np.mean(o)
names = [f'HP{k:02d}_s96' for k in range(12)] + ['VAlx_s96', 'VAlx_s197', 'VAlxG_s96', 'VAlxG_s197', 'VAsxL_s96', 'VAsxL_s197']
F = {}
for n in names:
    try: F[n] = flat(ld(n))
    except Exception as e: print('missing', n)
for n in F: print(f'{n:14s} {wp(F[n]):.4f}')
def avg(ns): return np.mean([F[n] for n in ns], 0)
B2 = ['VAlx_s96', 'VAlx_s197']; B4 = ['VAlx_s96', 'VAlx_s197', 'VAlxG_s96', 'VAlxG_s197']
HP = [f'HP{k:02d}_s96' for k in range(12)]
print('\nB2 (VAlx pair)        ', round(wp(avg(B2)), 4))
print('B4 (VAlx+VAlxG)       ', round(wp(avg(B4)), 4))
print('12 HP models          ', round(wp(avg(HP)), 4))
print('12 HP + 6 others (18) ', round(wp(avg(list(F))), 4))
top4 = sorted(HP, key=lambda n: -wp(F[n]))[:4]; print('best-4 HP by V2 (optimistic)', top4, round(wp(avg(top4)), 4))
