"""MECHANISM TEST (c): does an over-trained teacher 'memorise' its training sequences (its targets there ~ noisy labels) more than an
early-stopped one? For each teacher file: WP of teacher predictions vs labels on (a) TRAIN sequences the members were trained on
(fit, in-sample) and (b) train HOLDOUT sequences (never trained on), plus on V2. Memorisation gap = in-sample - holdout."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
S = splits(); _, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
rng = np.random.default_rng(0); fit = np.sort(rng.choice(S['fit'], 400, replace=False)); hold = S['hold']; v2 = S['v2']
need = (np.arange(L) >= 99).astype(np.float32)
def wp(T, ids, y, m): return score(np.asarray(y[ids]).astype(np.float32), np.asarray(T[ids]).astype(np.float32), np.asarray(m[ids]).astype(np.float32) * need)[0]
for name, path in (('teacher12 (KD chain, 14-ep roots)', '/dev/shm/train_tch12.npy'), ('E8 (6 early-stopped label models)', '/dev/shm/train_tchE8.npy')):
    T = np.load(path, mmap_mode='r'); TV = np.load(path.replace('train_', 'valid_'), mmap_mode='r')
    a, b, c = wp(T, fit, Y, PM), wp(T, hold, Y, PM), wp(TV, v2, VY, VM)
    print(f'{name:36s} in-sample train {a:.4f} | holdout {b:.4f} | gap {a - b:+.4f} | V2 {c:.4f}', flush=True)
