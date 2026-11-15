"""Honest simulation of a period-dependent r3 readout that is UPDATED along the sequence: P(valid period) from the first 99 / 400 / 1000 / 3000 rows (logistic regression on the selector's
summary statistics, trained on fit vs V1 only); rows [99,400) use the 99-row estimate, [400,1000) the 400-row one, and so on.  Prediction is linear in w15 (files at 0.4 and 1.0).
usage: fx_prsim2.py SPEC      SPEC = NAME or NAME:w+NAME:w"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj, fbm
from common import splits
from sklearn.linear_model import LogisticRegression
spec = sys.argv[1]; terms = [(t.split(':')[0], float(t.split(':')[1]) if ':' in t else 1.0) for t in spec.split('+')]
Z = np.load('/dev/shm/fx_period3_r3.npz'); FT, FV, it, iv, NS = Z['FT'], Z['FV'], Z['it'], Z['iv'], Z['NS']
sp = splits(); fit = set(sp['fit'].tolist()); v1 = set(sp['v1'].tolist()); a = np.array([i in fit for i in it]); b = np.array([i in v1 for i in iv])
PT = np.zeros((len(NS), len(it))); PV = np.zeros((len(NS), len(iv)))
for k in range(len(NS)):
    X = np.concatenate([FT[k][a], FV[k][b]]); y = np.concatenate([np.zeros(a.sum()), np.ones(b.sum())]); mu = X.mean(0); sd = X.std(0) + 1e-6
    m = LogisticRegression(C=0.03, class_weight='balanced', max_iter=5000).fit((X - mu) / sd, y); PT[k] = m.predict_proba((FT[k] - mu) / sd)[:, 1]; PV[k] = m.predict_proba((FV[k] - mu) / sd)[:, 1]
posT = {int(s): j for j, s in enumerate(it)}; posV = {int(s): j for j, s in enumerate(iv)}
W0, W1 = 0.4, 1.0; L = 20000; WARM = 99; EDG = [0] + [int(n) for n in NS[1:]] + [L]            # stage k covers rows [EDG[k], EDG[k+1])
def lo_hi(pref, idx):
    lo = sum(w * np.asarray(np.load(pref + n + '.npy', mmap_mode='r')[idx], np.float32) for n, w in terms); hi = sum(w * np.asarray(np.load(pref + n + '_y10.npy', mmap_mode='r')[idx], np.float32) for n, w in terms); return lo, hi
def wrow(pk, fn, stages):
    w = np.zeros(L, np.float32)
    for k in range(len(NS)):
        kk = min(k, stages - 1); w[EDG[k]:EDG[k + 1]] = fn(pk[kk])
    return w
def acc(S, p, yy, ww):
    for k in (0, 1):
        w_ = ww[k]; pp = p[:, k].astype(np.float64); y_ = yy[:, k].astype(np.float64); S[k] += [w_.sum(), (w_ * pp).sum(), (w_ * y_).sum(), (w_ * pp * pp).sum(), (w_ * y_ * y_).sum(), (w_ * pp * y_).sum()]
def fin(S):
    r = []
    for k in (0, 1):
        s, sp_, sy, spp, syy, spy = S[k]; cov = spy / s - sp_ * sy / s ** 2; r.append(cov / np.sqrt((spp / s - (sp_ / s) ** 2) * (syy / s - (sy / s) ** 2)))
    return float(np.mean(r))
pol = {'fixed .68': (lambda p: .68, 1), 'fixed .40': (lambda p: .40, 1), 'fixed .85': (lambda p: .85, 1), 'fixed 1.0': (lambda p: 1.0, 1),
       'hard .85/.40, 99 rows only': (lambda p: .40 if p >= .5 else .85, 1), 'hard .85/.40, updated to 3000': (lambda p: .40 if p >= .5 else .85, 4),
       'hard 1.0/.40, updated to 3000': (lambda p: .40 if p >= .5 else 1.0, 4), 'hard 1.0/.25, updated to 3000': (lambda p: .25 if p >= .5 else 1.0, 4),
       'soft 1.0->.40, 99 rows only': (lambda p: 1.0 - .60 * p, 1), 'soft 1.0->.40, updated to 3000': (lambda p: 1.0 - .60 * p, 4), 'soft 1.0->.25, updated to 3000': (lambda p: 1.0 - .75 * p, 4),
       'soft .85->.40, updated to 3000': (lambda p: .85 - .45 * p, 4), 'soft .85->.25, updated to 3000': (lambda p: .85 - .60 * p, 4)}
SH = {n: np.zeros((2, 6)) for n in pol}; SV = {n: np.zeros((2, 6)) for n in pol}
yb, wb, _ = fx_hj.base()
for j in np.where(fx_hj.RH == 3)[0]:
    s = int(fx_hj.HOLD[j]); lo, hi = lo_hi(fx_hj.PH + 'T_', j); d = (hi - lo) / (W1 - W0); ww = [np.abs(yb[j][:, k]).astype(np.float64) * wb[j] for k in (0, 1)]
    for n, (fn, st) in pol.items(): acc(SH[n], np.clip(lo + (wrow(PT[:, posT[s]], fn, st) - W0)[:, None] * d, -2, 2), yb[j], ww)
Y = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r'); v2 = np.sort(fbm.V2)
for s in v2[fbm.RV[v2] == 3]:
    s = int(s); lo, hi = lo_hi(fbm.PRED, s); d = (hi - lo) / (W1 - W0); yy = np.clip(np.asarray(Y[s], np.float32), -2, 2); m = np.asarray(M[s]).astype(np.float64).copy(); m[:WARM] = 0; ww = [np.abs(yy[:, k]).astype(np.float64) * m for k in (0, 1)]
    for n, (fn, st) in pol.items(): acc(SV[n], np.clip(lo + (wrow(PV[:, posV[s]], fn, st) - W0)[:, None] * d, -2, 2), yy, ww)
h0, v0 = fin(SH['fixed .68']), fin(SV['fixed .68']); print(spec, '| fixed .68: hold r3 %.5f  V2 r3 %.5f | differences in 1e-4' % (h0, v0))
for n in pol: h, v = fin(SH[n]), fin(SV[n]); print(f'  {n:34s} hold {1e4 * (h - h0):+6.1f}   V2 {1e4 * (v - v0):+6.1f}   mean {1e4 * ((h - h0) + (v - v0)) / 2:+6.1f}')
