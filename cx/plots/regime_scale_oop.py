"""Does the optimal RELATIVE prediction scale across groups (tick regimes; large-tick sub-markets) move with the period?
Pooled weighted Pearson is not invariant to per-group scale. Fit per-group scale factors on ALL valid for the average of cached
predictions: TRAIN-ONLY models (all valid = new period, like the test) vs in-period. Optimum far from 1 out of period -> a site-tunable lever.
python plots/regime_scale_oop.py M1+M2 [...]"""
import numpy as np, sys, os
from scipy.optimize import minimize
sys.path.insert(0, '/workspace/cx'); from common import *
sys.argv, specs = sys.argv[:1], sys.argv[1:]
exec(open('/workspace/cx/plots/v2abs.py').read().split('def wp')[0])
allv = np.arange(len(U)); C = np.load(D + 'lt_cluster_valid.npy'); v2s = set(splits()['v2'].tolist())
grp = np.where(reg < 3, reg, 3 + C)  # 0,1,2 small regimes; 3,4,5 = large tick c0,c1,c2
def stats(ids, P):
    S = np.zeros((2, 6, 6))  # target, group, [W, Swy, Swp, Swyy, Swpp, Swyp]
    for i in ids:
        m = VM[i] * (np.arange(L) >= 99); k = m > 0; y = np.clip(np.asarray(VY[i], np.float64)[k], -2, 2); p = np.clip(P[i][k].astype(np.float64), -2, 2); w0 = m[k]
        for t in range(2):
            w = np.abs(y[:, t]) * w0; yy, pp = y[:, t], p[:, t]
            S[t, grp[i]] += [w.sum(), (w * yy).sum(), (w * pp).sum(), (w * yy * yy).sum(), (w * pp * pp).sum(), (w * yy * pp).sum()]
    return S
def score(S, k):
    o = []
    for t in range(2):
        W, a, b, c, d, e = [S[t, :, j] for j in range(6)]
        Wt = W.sum(); my = a.sum() / Wt; mp = (k * b).sum() / Wt
        cov = (k * e).sum() / Wt - my * mp; vy = c.sum() / Wt - my ** 2; vp = (k * k * d).sum() / Wt - mp ** 2
        o.append(cov / np.sqrt(vy * vp))
    return np.mean(o)
for spec in specs:
    ns = spec.split('+'); fs = [f'/dev/shm/q_{n}.npz' for n in ns]
    if not all(os.path.exists(f) for f in fs): print(spec, '(missing cache)'); continue
    P = sum(np.load(f)['v'].astype(np.float32) for f in fs) / len(fs)
    for nm, ids in [('ALLV', allv), ('V1', np.array([i for i in allv if i not in v2s])), ('V2', np.array(sorted(v2s)))]:
        S = stats(ids, P); base = score(S, np.ones(6))
        r4 = minimize(lambda z: -score(S, np.exp(np.r_[0, z, z[2], z[2]])), np.zeros(3), method='Nelder-Mead').x
        k4 = np.exp(np.r_[0, r4, r4[2], r4[2]])
        r6 = minimize(lambda z: -score(S, np.exp(np.r_[0, z])), np.zeros(5), method='Nelder-Mead', options={'maxiter': 4000}).x
        k6 = np.exp(np.r_[0, r6])
        print(f'{spec[:40]:40s} {nm}: base {base:.4f} | regime-scale {score(S, k4):.4f} k(r1,r2,r3)={k4[1]:.2f},{k4[2]:.2f},{k4[3]:.2f} | +submarket {score(S, k6):.4f} k(r3 c0,c1,c2)={k6[3]:.2f},{k6[4]:.2f},{k6[5]:.2f}', flush=True)
