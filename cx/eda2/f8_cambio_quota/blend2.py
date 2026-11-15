"""Global-metric check of the reg-3 blend with scale preserved: NP = P + b*z within reg 3 (age buckets), rescaled to the original weighted std of P in reg 3.
b fitted on one half by GLOBAL score of that half, applied to the other half."""
import numpy as np, sys
sys.path.insert(0, '.'); from build import RN
R = np.load('rows.npy', mmap_mode='r'); c = {n: np.asarray(R[:, k]) for k, n in enumerate(RN)}
UN = np.array([.125, .241, .469, .657]); u = UN[c['reg'].astype(int)]
Y0 = np.clip(c['y0'] * u, -2, 2); Y1 = np.clip(c['y1'] * u, -2, 2); dn = np.sign(c['nb'] + c['na'])
def wp1(y, p):
    p = np.clip(p, -2, 2); w = np.abs(y); s = w.sum(); my = (w * y).sum() / s; mp = (w * p).sum() / s
    return (w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum())
def score(sel, P0, P1): return .5 * (wp1(Y0[sel], P0[sel]) + wp1(Y1[sel], P1[sel]))
G = int(sys.argv[1]) if len(sys.argv) > 1 else 3
P0, P1 = c['p0'], c['p1']
s = (c['reg'] == G) & (dn != 0); ix = np.flatnonzero(s)
pr = np.clip(np.load(f'clfprob_g{G}.npy'), 1e-4, 1 - 1e-4); z = np.zeros(len(P0)); z[ix] = np.log(pr / (1 - pr))
sg = c['reg'] == G; ag = c['age']
def apply(b, sel):
    Q0, Q1 = P0.copy(), P1.copy(); Q0[sel] = P0[sel] + b * z[sel]; Q1[sel] = P1[sel] - b * z[sel]
    for Q, P, Y in ((Q0, P0, Y0), (Q1, P1, Y1)):
        w = np.abs(Y[sel]); m0 = (w * P[sel]).sum() / w.sum(); m1 = (w * Q[sel]).sum() / w.sum()
        sd0 = np.sqrt((w * (P[sel] - m0) ** 2).sum() / w.sum()); sd1 = np.sqrt((w * (Q[sel] - m1) ** 2).sum() / w.sum())
        Q[sel] = m0 + (Q[sel] - m1) * sd0 / sd1
    return Q0, Q1
grid = [0, .01, .02, .03, .05, .08, .12]
tot0, tot1 = [], []
for f in (0, 1):
    A = c['half'] == f; Bh = ~A
    best = max(grid, key=lambda b: score(A, *apply(b, sg & A)))
    Q0, Q1 = apply(best, sg & Bh)
    print(f'reg {G} b fit on half {f} = {best}; eval half {1-f}: global base {score(Bh, P0, P1):.5f} -> {score(Bh, Q0, Q1):.5f}  (reg {score(sg & Bh, P0, P1):.4f} -> {score(sg & Bh, Q0, Q1):.4f})')
