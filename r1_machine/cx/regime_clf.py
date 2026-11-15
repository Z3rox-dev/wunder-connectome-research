"""Tick-regime classifier on the 99 warm-up rows (causal: decided before the first prediction). Features per column: mean, std (population),
mean |dx| over the 98 diffs, change rate (|dx| > 1e-6). Multinomial logistic regression on 4000 train sequences -> runs/regime_clf.npz."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.linear_model import LogisticRegression
X, Y = load('train'); VX, VY = load('valid'); sp = splits(); UN = np.array([0.125, 0.241, 0.469, 0.657])
UT = np.load(D + 'train_unit.npy'); UV = np.load(D + 'valid_unit.npy')
def feats(XX, ids, T=99):
    out = []
    for i in ids:
        x = np.asarray(XX[i][:T], np.float32); d = np.abs(np.diff(x, axis=0))
        out.append(np.r_[x.mean(0), x.std(0), d.mean(0), (d > 1e-6).mean(0)])
    return np.array(out, np.float64)
rs = np.random.RandomState(0); tr = np.sort(rs.choice(np.arange(10607), 4000, replace=False))
F = feats(X, tr); y = np.argmin(np.abs(UT[tr][:, None] - UN[None]), 1); mu, sd = F.mean(0), F.std(0) + 1e-6
clf = LogisticRegression(max_iter=5000, C=1.0).fit((F - mu) / sd, y)
Fv = feats(VX, np.arange(1873)); yv = np.argmin(np.abs(UV[:, None] - UN[None]), 1); pv = clf.predict((Fv - mu) / sd)
print('valid 4-regime acc %.4f | large-vs-rest acc %.4f (false large %d, missed %d)' % (np.mean(pv == yv), np.mean((pv == 3) == (yv == 3)), np.sum((pv == 3) & (yv != 3)), np.sum((pv != 3) & (yv == 3))))
np.savez('runs/regime_clf.npz', mu=mu.astype(np.float32), sd=sd.astype(np.float32), coef=clf.coef_.astype(np.float32), b=clf.intercept_.astype(np.float32))
