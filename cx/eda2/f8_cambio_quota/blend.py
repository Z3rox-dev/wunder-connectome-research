"""WP gain from blending the cross-fit direction classifier into the model: p0' = p0 + b*z, p1' = p1 - b*z, z = logit(prob) (optionally per age bucket).
b chosen on one half (grid, WP on that half), applied to the other. Global gain = regime gain x regime share (approx via full recompute)."""
import numpy as np, sys
sys.path.insert(0, '.'); from build import RN
R = np.load('rows.npy', mmap_mode='r'); c = {n: np.asarray(R[:, k]) for k, n in enumerate(RN)}
UN = np.array([.125, .241, .469, .657]); u = UN[c['reg'].astype(int)]
Y0 = np.clip(c['y0'] * u, -2, 2); Y1 = np.clip(c['y1'] * u, -2, 2); dn = np.sign(c['nb'] + c['na'])
def wp1(y, p):
    p = np.clip(p, -2, 2); w = np.abs(y); s = w.sum(); my = (w * y).sum() / s; mp = (w * p).sum() / s
    return (w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum())
def score(sel, P0, P1): return .5 * (wp1(Y0[sel], P0[sel]) + wp1(Y1[sel], P1[sel]))
P0, P1 = c['p0'].copy(), c['p1'].copy(); base_all = score(np.ones(len(P0), bool), P0, P1)
NP0, NP1 = P0.copy(), P1.copy()
grid = np.r_[-.1, -.05, -.02, 0, .01, .02, .03, .05, .08, .12, .16, .2, .3]
for g in [int(a) for a in sys.argv[1:]]:
    s = (c['reg'] == g) & (dn != 0); ix = np.flatnonzero(s)
    pr = np.clip(np.load(f'clfprob_g{g}.npy'), 1e-4, 1 - 1e-4); z = np.zeros(len(P0)); z[ix] = np.log(pr / (1 - pr))
    sg = c['reg'] == g      # rows with dn==0 (end of seq) keep z=0
    ag = c['age']; buckets = [(0, 20), (20, 200), (200, 1e9)]
    for f in (0, 1):
        A = sg & (c['half'] == f); Bm = sg & (c['half'] != f)
        for lo, hi in buckets:
            bA = A & (ag >= lo) & (ag < hi); bB = Bm & (ag >= lo) & (ag < hi)
            best = max(grid, key=lambda b: score(A, np.where(bA, P0 + b * z, P0), np.where(bA, P1 - b * z, P1)))
            NP0[bB] = P0[bB] + best * z[bB]; NP1[bB] = P1[bB] - best * z[bB]
            print(f'reg {g} fit-half {f} age {lo}-{hi}: b={best}', flush=True)
    for f in (0, 1):
        sel = sg & (c['half'] == f)
        print(f'reg {g} eval-half {f}: base {score(sel, P0, P1):.4f} blend {score(sel, NP0, NP1):.4f}')
    print(f'reg {g} both halves: base {score(sg, P0, P1):.4f} blend {score(sg, NP0, NP1):.4f}')
print(f'GLOBAL base {base_all:.5f} blended {score(np.ones(len(P0), bool), NP0, NP1):.5f}')
