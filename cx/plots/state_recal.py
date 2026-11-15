"""Post-hoc per-state scale recalibration for the GLOBAL metric: prediction multiplied by a factor per (regime, a6 bin), fitted on V1 (weighted LS of y on p within each cell), applied to V2. Oracle regime (upper bound)."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); yv = np.asarray(VY[:]).astype(np.float32); sp = splits(); UV = np.load(D + 'valid_unit.npy')
P = np.load('/dev/shm/q_ENS_UT3.npz')['v'].astype(np.float32)
A6 = np.stack([np.asarray(VX[i][:, 110], np.float32) for i in range(len(VY))])
bins = [-99, -5, 0, 1, 2, 99]; ab = np.digitize(A6, bins[1:-1]); reg = np.stack([np.full(L, int(np.argmin(np.abs(np.array([.125, .241, .469, .657]) - u)))) for u in UV])
cell = reg * 10 + ab
def wp(y, p, m):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); out = []
    for k in range(2):
        w = np.abs(y[..., k]) * m; s = w.sum(); my, mp = (w * y[..., k]).sum() / s, (w * p[..., k]).sum() / s
        out.append((w * (y[..., k] - my) * (p[..., k] - mp)).sum() / np.sqrt((w * (y[..., k] - my) ** 2).sum() * (w * (p[..., k] - mp) ** 2).sum()))
    return float(np.mean(out))
v1, v2 = sp['v1'], sp['v2']; P2 = P[v2].copy()
for k in range(2):
    for c in np.unique(cell):
        s1 = (cell[v1] == c); y1 = np.clip(yv[v1][..., k][s1], -2, 2); p1 = np.clip(P[v1][..., k][s1], -2, 2); w1 = np.abs(y1) * VM[v1][s1]
        if w1.sum() < 10: continue
        a = (w1 * p1 * y1).sum() / max((w1 * p1 * p1).sum(), 1e-8); s2 = (cell[v2] == c); P2[..., k][s2] *= a
print(f'V2 base {wp(yv[v2], P[v2], VM[v2]):.5f}  per-(regime, a6-bin) scale recal {wp(yv[v2], P2, VM[v2]):.5f}')
