"""Gated residual corrector: fit and apply only on r3 rows with age (rows since last i0 change, causal) >= G; elsewhere raw ensemble.
argv: G group [rounds]"""
import sys, numpy as np, lightgbm as lgb
from ev import *
exec(open(OUT + 'groups.py').read())
G = int(sys.argv[1]); grp = sys.argv[2]; NR = int(sys.argv[3]) if len(sys.argv) > 3 else 150
prm = dict(objective='regression', learning_rate=0.03, num_leaves=15, min_data_in_leaf=5000, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=4)
age = col('age'); gate = age >= G
res = []
for h in (1, 0):
    f, e = (HALFV != h) & gate, HALFV == h; base = P[e].copy(); ge = gate[e]
    X = np.c_[P, la, GR[grp]]; pr = base.copy()
    for k in range(2):
        yk = np.clip(Y[f, k], -2, 2); ww = np.abs(yk); pf = P[f, k]; c = (ww * yk * pf).sum() / (ww * pf * pf).sum()
        bst = lgb.train(prm, lgb.Dataset(X[f], yk, weight=ww, init_score=c * pf), NR)
        pr[ge, k] = c * P[e][ge, k] + bst.predict(X[e][ge])
    res.append(report(f'gate age>={G} {grp} r{NR}', h, pr, base) - glob(h, base))
print(f'SUMMARY gate {G} {grp} r{NR}: d h1 {res[0]:+.5f} h0 {res[1]:+.5f} mean {np.mean(res):+.5f}', flush=True)
