"""Sequence-level domain classifier: train sequences vs valid V1 sequences (features only, never labels). Gives importance weights
w = p/(1-p) for train sequences (clipped, mean 1) to emphasise valid-like training sequences. V2 is never used."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
X, Y = load('train'); VX, VY = load('valid'); sp = splits()
def feats(XX, idx):
    out = []
    for g in idx:
        x = np.asarray(XX[g, ::20], dtype=np.float32); d = np.abs(np.diff(x, axis=0))
        out.append(np.concatenate([x.mean(0), x.std(0), np.percentile(x, [10, 90], axis=0).ravel(), d.mean(0), (x[:, 110] < -5).mean(keepdims=True)]))
    return np.stack(out)
ntr = len(Y); Ft = feats(X, np.arange(ntr)); Fv = feats(VX, sp['v1'])
mu, sd = Ft.mean(0), Ft.std(0) + 1e-6; Ft = (Ft - mu) / sd; Fv = (Fv - mu) / sd
F = np.concatenate([Ft, Fv]); lab = np.r_[np.zeros(ntr), np.ones(len(Fv))]
clf = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced')
p = cross_val_predict(clf, F, lab, cv=5, method='predict_proba')[:, 1]
print('domain AUC (5-fold):', round(roc_auc_score(lab, p), 4))
pt = p[:ntr]; w = pt / (1 - pt); w = np.clip(w / np.median(w), 0.2, 5.0); w = w / w[sp['fit']].mean()
print('train weight quantiles 5/25/50/75/95%:', np.round(np.percentile(w[sp['fit']], [5, 25, 50, 75, 95]), 2), '| effective sample size share', round((w[sp['fit']].sum() ** 2 / (w[sp['fit']] ** 2).sum()) / len(sp['fit']), 3))
UT = np.load(D + 'train_unit.npy'); UV = np.load(D + 'valid_unit.npy'); US = np.array((0.125, 0.241, 0.469, 0.657))
rt = np.argmin(np.abs(UT[:, None] - US[None]), 1); rv = np.argmin(np.abs(UV[sp['v1']][:, None] - US[None]), 1)
print('regime share train / weighted train / V1:', np.round(np.bincount(rt[sp['fit']], minlength=4) / len(sp['fit']), 3), np.round(np.bincount(rt[sp['fit']], weights=w[sp['fit']], minlength=4) / w[sp['fit']].sum(), 3), np.round(np.bincount(rv, minlength=4) / len(rv), 3))
np.save(D + 'train_seqw.npy', w.astype(np.float32)); print('saved data/train_seqw.npy')
