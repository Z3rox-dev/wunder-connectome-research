"""Check of a package with the age-gated WL partner on r0: usage gatechk.py GATED BASE WLONLY [W0=0.5] [T0=100]   (prediction names under /dev/shm/pred, V2)
1. r1-r3 rows identical to BASE;  2. on r0 the output equals (1 - m) * BASE + m * WLONLY with m from the age rule of solution.py;  3. no non-finite / all-zero rows."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
G = np.load(PRED + sys.argv[1] + '.npy', mmap_mode='r'); B = np.load(PRED + sys.argv[2] + '.npy', mmap_mode='r'); W = np.load(PRED + sys.argv[3] + '.npy', mmap_mode='r'); AG = age_all()
W0 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5; T0 = float(sys.argv[5]) if len(sys.argv) > 5 else 100.0
mx = np.zeros(4); bad = 0; zero = 0; rec_err = []; frac = []; n0 = 0
for s in V2:
    g = np.asarray(G[s]).astype(np.float32); b = np.asarray(B[s]).astype(np.float32); r = RV[s]
    bad += int(~np.isfinite(g).all()); zero += int((np.abs(g[99:]).sum(1) == 0).sum())
    if r != 0: mx[r] = max(mx[r], np.abs(g - b).max()); continue
    w = np.asarray(W[s]).astype(np.float32); age = np.asarray(AG[s]).astype(np.float32)
    m = np.where(age <= T0, W0, np.where(age < 300, W0 * (1 - (age - T0) / max(300 - T0, 1)), 0.0)).astype(np.float32)[:, None]
    rec = (1 - m) * b + m * w; e = np.abs(rec - g)[99:]; rec_err.append(e.mean()); frac.append((e.max(1) < 4e-3).mean()); n0 += 1
print(f'{sys.argv[1]}: sequences with non-finite values {bad}; all-zero rows after warm-up {zero}')
print(f'r1/r2/r3 max |gated - base|: {mx[1]:.6f} / {mx[2]:.6f} / {mx[3]:.6f}   (0 = identical)')
print(f'r0 ({n0} sequences): mean |reconstruction - gated| {np.mean(rec_err):.5f}; rows reproduced within 0.004: {np.mean(frac):.4f} (min over sequences {np.min(frac):.4f})')
