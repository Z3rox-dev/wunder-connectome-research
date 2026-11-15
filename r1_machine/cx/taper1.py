"""r3 pair (WL5 + WL4) with the second network switched off in long quiets: honest packages run like the site, V2.
virtual package = HON5s_k on r0-r2; on r3 the pair (HON5q_k) in the age cells listed, the single WL5 (HON5s_k) in the others.  Paired bootstrap over sequences, plain and quiet-weighted."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
names = ['HON5s_k', 'HON5q_k']; MOM = moments(names); S = np.array([1.0, 0.0]); Q = np.array([0.0, 1.0])
def pack(cells_pair):
    W3 = np.stack([Q if c in cells_pair else S for c in range(NC)]); return [S, S, S, W3]
variants = {'single WL5 everywhere': pack([]), 'pair everywhere (= RT102 layout)': pack([0, 1, 2, 3, 4]), 'pair < 1000 rows, single beyond': pack([0, 1, 2, 3]), 'pair < 300 rows, single beyond': pack([0, 1, 2]), 'pair < 100 rows, single beyond': pack([0, 1])}
base = variants['pair everywhere (= RT102 layout)']
for lab, cw in (('plain', None), ('quiet-weighted 1/1/1/3/5', [1, 1, 1, 3, 5]), ('quiet-weighted 1/1/2/6/10', [1, 1, 2, 6, 10])):
    print(f'\n[{lab}]')
    for vn, w in variants.items():
        sc = compose_score(MOM, w, V2, cw)
        # paired bootstrap of the difference to the pair everywhere
        K = 2; idx = np.flatnonzero(sel(None, V2)); rng = np.random.RandomState(7); cwv = np.ones(NC) if cw is None else np.asarray(cw, float)
        def red(wreg):
            R = np.zeros((N, 2, 3, 3))
            for r in range(4):
                W = np.asarray(wreg[r], float); W = np.tile(W, (NC, 1)) if W.ndim == 1 else W; ss = np.flatnonzero(sel(r, V2))
                for cc in range(NC):
                    T = np.zeros((3, K + 2)); T[0, :K] = W[cc]; T[1, K] = 1; T[2, K + 1] = 1; R[ss] += cwv[cc] * np.einsum('ai,skij,bj->skab', T, MOM[ss, cc], T)
            return R
        RA, RB = red(w), red(base); d = []
        for _ in range(1000):
            ii = idx[rng.randint(0, len(idx), len(idx))]; d.append(corr(RA[ii].sum(0), np.array([1.0])) - corr(RB[ii].sum(0), np.array([1.0])))
        print(f'  {vn:36s} global {sc:.5f}   vs pair everywhere {np.mean(d) * 1e4:+5.2f}e-4 +- {np.std(d) * 1e4:.2f} (P>0 {np.mean(np.array(d) > 0):.2f})')
