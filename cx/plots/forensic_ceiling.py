"""Model-class noise ceiling with the 8 LE8T members: two disjoint 4-member halves; corrected score = score(8) / sqrt(rho_8) where rho_8 =
Spearman-Brown reliability of the 8-mean from the half-half weighted correlation (on scored rows, per target)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from plots.forensic_common import *
Y = np.asarray(VY); M = np.asarray(VM).copy(); M[:, :99] = False
H = []
for half in ((300, 500, 700, 900), (400, 600, 800, 1000)):
    s = None
    for sd in half:
        v = np.load(f'/dev/shm/q_LE8T_s{sd}.npz')['v'].astype(np.float32); s = v if s is None else s + v
    H.append(s / 4)
for nm, sel in [('ALL', np.ones(len(REG), bool))] + [(f'r{g}', REG == g) for g in range(4)]:
    out = []
    for k in range(2):
        y = np.clip(Y[sel][..., k][M[sel]], -2, 2); a = np.clip(H[0][sel][..., k][M[sel]], -2, 2); b = np.clip(H[1][sel][..., k][M[sel]], -2, 2)
        w = np.abs(y); r_ab = wp(a, b, None) if False else None
        def wc(u, v):
            mu, mv = (w * u).sum() / w.sum(), (w * v).sum() / w.sum(); return (w * (u - mu) * (v - mv)).sum() / np.sqrt((w * (u - mu) ** 2).sum() * (w * (v - mv) ** 2).sum())
        rab = wc(a, b); r8 = 2 * rab / (1 + rab); s8 = wc(y, (a + b) / 2)
        out.append((rab, s8, s8 / np.sqrt(r8)))
    o = np.mean(out, 0); print(f'{nm}: half-half corr {o[0]:.4f}  score(8) {o[1]:.4f}  noise-free ceiling {o[2]:.4f}  (+{o[2] - o[1]:.4f})', flush=True)
