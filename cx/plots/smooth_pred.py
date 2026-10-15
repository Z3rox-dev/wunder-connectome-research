"""Causal post-processing: EMA of the predictions, optionally restarted at every i0 quote change (a6 sentinel), since the target only changes there."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]); sp = splits(); yv = np.asarray(VY[:])
name = sys.argv[1] if len(sys.argv) > 1 else 'G5_tcn192'; P = np.load(f'/dev/shm/v_{name}.npy').astype(np.float32)
ev = np.stack([np.asarray(VX[g][:, 110]) < -5 for g in range(1873)])
def smooth(a, reset):
    out = P.copy(); s = P[:, 0].copy()
    for t in range(1, L):
        r = ev[:, t] if reset else np.zeros(1873, bool)
        s = np.where(r[:, None], P[:, t], (1 - a) * s + a * P[:, t]); out[:, t] = s
    return out
print(f'{name}: base  V1 {score(yv[sp["v1"]], P[sp["v1"]], VM[sp["v1"]])[0]:.4f}  V2 {score(yv[sp["v2"]], P[sp["v2"]], VM[sp["v2"]])[0]:.4f}', flush=True)
for reset in (True, False):
    for a in (0.5, 0.3, 0.15, 0.07):
        Q = smooth(a, reset); print(f'  EMA alpha={a} {"ripartenza ai cambi" if reset else "continua         "}  V1 {score(yv[sp["v1"]], Q[sp["v1"]], VM[sp["v1"]])[0]:.4f}  V2 {score(yv[sp["v2"]], Q[sp["v2"]], VM[sp["v2"]])[0]:.4f}', flush=True)
