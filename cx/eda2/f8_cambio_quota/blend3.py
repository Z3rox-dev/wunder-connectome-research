"""All regimes jointly: per-regime b (fit on half A by global score, coordinate-wise), scale preserved per regime; evaluate on half B."""
import numpy as np, sys
sys.path.insert(0, '.'); from build import RN
exec(open('blend2.py').read().split('G = int')[0])
P0, P1 = c['p0'], c['p1']
Z = np.zeros(len(P0))
for g in range(4):
    ix = np.flatnonzero((c['reg'] == g) & (dn != 0)); pr = np.clip(np.load(f'clfprob_g{g}.npy'), 1e-4, 1 - 1e-4); Z[ix] = np.log(pr / (1 - pr))
def apply(bs, half):
    Q0, Q1 = P0.copy(), P1.copy()
    for g in range(4):
        sel = (c['reg'] == g) & half
        Q0[sel] = P0[sel] + bs[g] * Z[sel]; Q1[sel] = P1[sel] - bs[g] * Z[sel]
        for Q, P, Y in ((Q0, P0, Y0), (Q1, P1, Y1)):
            w = np.abs(Y[sel]); m0 = (w * P[sel]).sum() / w.sum(); m1 = (w * Q[sel]).sum() / w.sum()
            sd0 = np.sqrt((w * (P[sel] - m0) ** 2).sum() / w.sum()); sd1 = np.sqrt((w * (Q[sel] - m1) ** 2).sum() / w.sum())
            Q[sel] = m0 + (Q[sel] - m1) * sd0 / sd1
    return Q0, Q1
grid = [0, .01, .02, .03, .05, .08]
for f in (0, 1):
    A = c['half'] == f; Bh = ~A; bs = [0, 0, 0, 0]
    for it in range(2):
        for g in range(4):
            bs[g] = max(grid, key=lambda b: score(A, *apply(bs[:g] + [b] + bs[g + 1:], A)))
    Q0, Q1 = apply(bs, Bh)
    print(f'b fit on half {f} = {bs}; eval half {1 - f}: global {score(Bh, P0, P1):.5f} -> {score(Bh, Q0, Q1):.5f} ({score(Bh, Q0, Q1) - score(Bh, P0, P1):+.5f})', flush=True)
