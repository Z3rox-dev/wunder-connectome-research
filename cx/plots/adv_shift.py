"""Adversarial validation train vs valid on the 112 raw columns (levels and row diffs): which columns separate the periods?
Per column: KS statistic (levels, diffs) on a row sample + LightGBM train-vs-valid AUC with gain importance."""
import numpy as np, sys
from scipy.stats import ks_2samp
sys.path.insert(0, '/workspace/cx')
D = '/workspace/cx/data/'
rng = np.random.default_rng(0)
def sample(name, n=200000):
    X = np.load(D + f'{name}_x.npy', mmap_mode='r'); S, T, F = X.shape
    s = rng.integers(0, S, n); t = rng.integers(100, T, n)
    x = np.asarray(X[s, t], np.float32); xp = np.asarray(X[s, t - 1], np.float32)
    return x, x - xp, s
xt, dt, st = sample('train'); xv, dv, sv = sample('valid')
F = xt.shape[1]; print('F', F)
ks = []
for j in range(F):
    a = ks_2samp(xt[:50000, j], xv[:50000, j]).statistic; b = ks_2samp(dt[:50000, j], dv[:50000, j]).statistic
    ks.append((a, b))
ks = np.array(ks)
import lightgbm as lgb
Xa = np.concatenate([np.c_[xt, dt], np.c_[xv, dv]]); ya = np.r_[np.zeros(len(xt)), np.ones(len(xv))]
grp = np.r_[st, sv + 10**6]; fold = (grp * 2654435761 % 5) == 0          # split by sequence
m = lgb.LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=63, subsample=.5, subsample_freq=1, colsample_bytree=.5, verbose=-1)
m.fit(Xa[~fold], ya[~fold])
from sklearn.metrics import roc_auc_score
print('AUC all cols', round(roc_auc_score(ya[fold], m.predict_proba(Xa[fold])[:, 1]), 4))
imp = m.booster_.feature_importance('gain'); imp = imp / imp.sum()
imp2 = imp[:F] + imp[F:]
order = np.argsort(-imp2)
print('col  gain  KSlev  KSdiff')
for j in order[:30]: print(f'{j:4d} {imp2[j]:.3f} {ks[j,0]:.3f} {ks[j,1]:.3f}')
np.save('/workspace/cx/logs/adv_shift.npy', np.c_[imp2, ks])
