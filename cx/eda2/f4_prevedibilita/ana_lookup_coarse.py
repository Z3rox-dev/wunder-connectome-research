"""Do model residuals have replicable structure on COARSE interpretable cells? residual mean per cell on V1 vs V2 (weighted corr),
plus the cross-fit gain when correcting with the other half's cell residual (shrunk)."""
import numpy as np
from common_f4 import *
c = add_derived(load_valid()); u = c['unit']; reg = c['reg'].astype(int); half = c['half']; cell6 = np.load('cellid.npy').astype(np.int64)
P = [c['p0'], c['p1']]; Yv = [c['y0'] * u, c['y1'] * u]
ab = np.digitize(c['age'], [1, 11, 61, 201, 1001])
def qb(f, nb):
    b = np.zeros(len(f), np.int64)
    for r in range(4):
        s = reg == r; b[s] = np.digitize(f[s], np.quantile(f[s], np.linspace(0, 1, nb + 1)[1:-1]))
    return b
defs = {
 'cella6 x eta': cell6 * 6 + ab,
 'cella6 x direzione ultimo cambio x eta': (cell6 * 3 + c['lastdir'].astype(np.int64) + 1) * 6 + ab,
 'cella6 x squilibrio q10': cell6 * 10 + qb(c['imb'], 10),
 'cella6 x squilibrio q5 x dir x eta': ((cell6 * 5 + qb(c['imb'], 5)) * 3 + c['lastdir'].astype(np.int64) + 1) * 6 + ab,
 'cella6 x spread x dir x cambio spread': ((cell6 * 4 + np.clip(c['spread'], 1, 4).astype(np.int64) - 1) * 3 + c['lastdir'].astype(np.int64) + 1) * 3 + c['lastsp'].astype(np.int64) + 1,
 'cella6 x mom10 q5 x dir': (cell6 * 5 + qb(c['mom10'], 5)) * 3 + c['lastdir'].astype(np.int64) + 1,
 'cella6 x svuotamento coda (bbdep-badep) q10': cell6 * 10 + qb(c['bbdep'] - c['badep'], 10),
}
base = wp(c, P[0], P[1])
for nm, key in defs.items():
    uk, iv = np.unique(key, return_inverse=True); K = len(uk)
    reps = []; Q = [P[0].copy(), P[1].copy()]
    for j in range(2):
        y = np.clip(Yv[j], -2, 2); w = np.abs(y); r = y - P[j]
        M = []
        for h in range(2):
            s = half == h; sw = np.bincount(iv[s], w[s], K); M.append((np.bincount(iv[s], r[s] * w[s], K) / np.maximum(sw, 1e-9), sw))
        (m1, w1), (m2, w2) = M; ok = (w1 > 0) & (w2 > 0); ww = np.minimum(w1, w2)[ok]
        a, b = m1[ok], m2[ok]; ma, mb = (a * ww).sum() / ww.sum(), (b * ww).sum() / ww.sum()
        reps.append((ww * (a - ma) * (b - mb)).sum() / np.sqrt((ww * (a - ma) ** 2).sum() * (ww * (b - mb) ** 2).sum()))
        n = [np.bincount(iv[half == h], None, K) for h in range(2)]
        for h in range(2):
            mo, no = M[1 - h][0], n[1 - h]; s = half == h
            Q[j][s] = P[j][s] + (mo * no / (no + 20000))[iv[s]]
    print(f'{nm:48s} celle {K:5d} | corr residui V1~V2 (pesata) t0 {reps[0]:+.3f} t1 {reps[1]:+.3f} | guadagno incrociato {wp(c, Q[0], Q[1]) - base:+.5f} ' + ' '.join(f'r{r} {wp(c, Q[0], Q[1], reg == r) - wp(c, P[0], P[1], reg == r):+.4f}' for r in range(4)), flush=True)
