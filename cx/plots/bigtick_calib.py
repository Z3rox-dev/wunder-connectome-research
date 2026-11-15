"""Is the large-tick readout mis-specified? (1) reliability: mean target per prediction decile, valid vs holdout; (2) nonlinear per-regime recalibration
(isotonic-like piecewise-constant map p -> E_w[y|p-bin], 20 bins, fit on V1 large tick, applied to V2) and its effect on the GLOBAL metric."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); yv = np.asarray(VY[:]).astype(np.float32); sp = splits()
X, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = sp['hold']; yh = np.asarray(Y[idh]).astype(np.float32); wh = np.asarray(PM[idh]).astype(np.float32)
UV = np.load(D + 'valid_unit.npy'); UT = np.load(D + 'train_unit.npy')[idh]
E = np.load('/dev/shm/q_ENS_HIER3.npz'); Pv, Ph = E['v'].astype(np.float32), E['h'].astype(np.float32)
def wp(y, p, m):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); out = []
    for k in range(2):
        w = np.abs(y[..., k]) * m; s = w.sum(); my, mp = (w * y[..., k]).sum() / s, (w * p[..., k]).sum() / s
        out.append((w * (y[..., k] - my) * (p[..., k] - mp)).sum() / np.sqrt((w * (y[..., k] - my) ** 2).sum() * (w * (p[..., k] - mp) ** 2).sum()))
    return float(np.mean(out))
bv, bh = np.abs(UV - 0.657) < 0.03, np.abs(UT - 0.657) < 0.03
for tag, y, m, P, b in (('valid', yv, VM, Pv, bv), ('holdout', yh, wh, Ph, bh)):
    yy = np.clip(y[b][:, 99:, 0], -2, 2).ravel(); pp = np.clip(P[b][:, 99:, 0], -2, 2).ravel(); ww = (np.abs(yy) * m[b][:, 99:].ravel()); s = ww > 0
    q = np.quantile(pp[s], np.linspace(0, 1, 11)); idx = np.clip(np.digitize(pp[s], q[1:-1]), 0, 9)
    rel = [(pp[s][idx == k].mean(), (ww[s][idx == k] * yy[s][idx == k]).sum() / ww[s][idx == k].sum()) for k in range(10)]
    print(f'{tag:8s} large tick t0 reliability (mean pred -> weighted mean target): ' + ' '.join(f'{a:+.2f}>{c:+.2f}' for a, c in rel))
v1, v2 = sp['v1'], sp['v2']; P2 = Pv[v2].copy(); b1, b2 = bv[v1], bv[v2]
for k in range(2):
    p1 = np.clip(Pv[v1][b1][:, 99:, k], -2, 2).ravel(); y1 = np.clip(yv[v1][b1][:, 99:, k], -2, 2).ravel(); w1 = np.abs(y1) * VM[v1][b1][:, 99:].ravel(); s = w1 > 0
    q = np.quantile(p1[s], np.linspace(0, 1, 21)); i1 = np.clip(np.digitize(p1[s], q[1:-1]), 0, 19)
    mapv = np.array([(w1[s][i1 == j] * y1[s][i1 == j]).sum() / max(w1[s][i1 == j].sum(), 1e-9) for j in range(20)])
    sub = P2[b2][..., k]; sub2 = mapv[np.clip(np.digitize(np.clip(sub, -2, 2), q[1:-1]), 0, 19)]
    tmp = P2[b2]; tmp[..., k] = sub2; P2[b2] = tmp
print(f'V2 base {wp(yv[v2], Pv[v2], VM[v2]):.5f} -> large-tick nonlinear recal {wp(yv[v2], P2, VM[v2]):.5f}; large tick alone base {wp(yv[v2][b2], Pv[v2][b2], VM[v2][b2]):.4f} -> {wp(yv[v2][b2], P2[b2], VM[v2][b2]):.4f}')
