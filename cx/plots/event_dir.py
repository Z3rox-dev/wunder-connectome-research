"""Can the direction of a PAST i0 quote change be read from the features alone (no labels)? Train logistic on price-block changes at the
event row (+ volume level shifts) with CLEAN labels (touch outcomes, |t0|,|t1| <= 1 tick, where the family is fixed by that event only),
half of the large-tick valid sequences; test accuracy on the other half (touch and run outcomes separately)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.linear_model import LogisticRegression
VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); lt = np.load(D + 'lt_cluster_valid.npy')
F, Yf, T, S = [], [], [], []
for i in np.where(lt >= 0)[0]:
    x = np.asarray(VX[i], np.float32); y = np.asarray(VY[i], np.float32)
    ch = np.where(x[:, 110] < -5)[0]; ch = ch[(ch >= 2)]
    if not len(ch): continue
    d = x[ch] - x[ch - 1]; yt = np.round(y[ch - 1] / 0.657)
    F.append(np.c_[d[:, 0:44], x[ch, 0:44], x[ch - 1, 0:44]]); Yf.append(np.sign(yt[:, 0] - yt[:, 1])); T.append(np.abs(yt).max(1) <= 1); S.append(np.full(len(ch), i))
F, Yf, T, S = map(np.concatenate, (F, Yf, T, S)); ok = Yf != 0; F, Yf, T, S = F[ok], Yf[ok], T[ok], S[ok]
tr = (S % 2 == 0) & T; te = S % 2 == 1
lr = LogisticRegression(max_iter=2000, C=1.0).fit(F[tr], Yf[tr] > 0)
pr = lr.predict(F[te])
print('events', len(F), '| test accuracy: touch outcomes', (pr[te[te] & T[te]] if False else (pr == (Yf[te] > 0))[T[te]]).mean().round(4), ' run outcomes', (pr == (Yf[te] > 0))[~T[te]].mean().round(4))
np.save('/workspace/cx/plots/png/event_dir_coef.npy', np.r_[lr.coef_[0], lr.intercept_])
