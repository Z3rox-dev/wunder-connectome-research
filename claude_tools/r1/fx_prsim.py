"""Honest simulation of a PERIOD-DEPENDENT r3 readout.  The prediction is linear in w15, so any w15 is an exact interpolation between the files at w15 = 0.4 (default) and w15 = 1.0.
Period classifier: logistic regression on the summary statistics of the first 99 rows, trained on fit (train period) vs V1 (valid period) only; applied to hold pieces and V2 pieces.
usage: fx_prsim.py NAME [NAME2:w ...]   (single net, or a pair like SPV_kd15:.45+SPVG_kd15:.55)"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj, fbm
from common import splits
from sklearn.linear_model import LogisticRegression
spec = sys.argv[1]; terms = [(t.split(':')[0], float(t.split(':')[1]) if ':' in t else 1.0) for t in spec.split('+')]
Z = np.load('/dev/shm/fx_period2_feats.npz'); FT, FV, RT, RV = Z['FT'], Z['FV'], Z['RT'], Z['RV']
sp = splits(); fit = np.sort(sp['fit']); hold = fx_hj.HOLD; v1 = np.sort(sp['v1']); v2 = np.sort(fbm.V2)
a = fit[RT[fit] == 3]; b = v1[RV[v1] == 3]; X = np.concatenate([FT[a], FV[b]]); y = np.concatenate([np.zeros(len(a)), np.ones(len(b))]); mu = X.mean(0); sd = X.std(0) + 1e-6
clf = LogisticRegression(C=0.03, class_weight='balanced', max_iter=5000).fit((X - mu) / sd, y)
ph = clf.predict_proba((FT[hold] - mu) / sd)[:, 1]; pv = clf.predict_proba((FV - mu) / sd)[:, 1]          # P(valid period)
W0, W1 = 0.4, 1.0; L = 20000; WARM = 99
def lo_hi(pref, idx):
    lo = sum(w * np.asarray(np.load(pref + n + '.npy', mmap_mode='r')[idx], np.float32) for n, w in terms); hi = sum(w * np.asarray(np.load(pref + n + '_y10.npy', mmap_mode='r')[idx], np.float32) for n, w in terms); return lo, hi
def score(pred_fn, judge):
    # pooled weighted Pearson over r3 pieces (mean of the two targets), like the judges
    S = np.zeros((2, 6))
    if judge == 'hold':
        yb, wb, _ = fx_hj.base(); jj = np.where(fx_hj.RH == 3)[0]
        for j in jj:
            lo, hi = lo_hi(fx_hj.PH + 'T_', j); p = np.clip(pred_fn(lo, hi, ph[j]), -2, 2)
            for k in (0, 1):
                ww = np.abs(yb[j][:, k]).astype(np.float64) * wb[j]; pp = p[:, k].astype(np.float64); yy = yb[j][:, k].astype(np.float64)
                S[k] += [ww.sum(), (ww * pp).sum(), (ww * yy).sum(), (ww * pp * pp).sum(), (ww * yy * yy).sum(), (ww * pp * yy).sum()]
    else:
        Y = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r')
        for s in v2[RV[v2] == 3]:
            lo, hi = lo_hi(fbm.PRED, s); p = np.clip(pred_fn(lo, hi, pv[s]), -2, 2); yy_ = np.clip(np.asarray(Y[s], np.float32), -2, 2); m = np.asarray(M[s]).astype(np.float32).copy(); m[:WARM] = 0
            for k in (0, 1):
                ww = np.abs(yy_[:, k]).astype(np.float64) * m; pp = p[:, k].astype(np.float64); yy = yy_[:, k].astype(np.float64)
                S[k] += [ww.sum(), (ww * pp).sum(), (ww * yy).sum(), (ww * pp * pp).sum(), (ww * yy * yy).sum(), (ww * pp * yy).sum()]
    r = []
    for k in (0, 1):
        s, sp_, sy, spp, syy, spy = S[k]; cov = spy / s - sp_ * sy / s ** 2; r.append(cov / np.sqrt((spp / s - (sp_ / s) ** 2) * (syy / s - (sy / s) ** 2)))
    return float(np.mean(r))
def at(w): return lambda lo, hi, p: lo + (w - W0) / (W1 - W0) * (hi - lo)
pol = {'fixed .40': at(.40), 'fixed .50': at(.50), 'fixed .68': at(.68), 'fixed .85': at(.85), 'fixed 1.0': at(1.0),
       'hard  train .85 / valid .40 (thr .5)': lambda lo, hi, p: at(.40 if p >= .5 else .85)(lo, hi, p),
       'hard  train 1.0 / valid .40 (thr .5)': lambda lo, hi, p: at(.40 if p >= .5 else 1.0)(lo, hi, p),
       'soft  .85 -> .40 by P(valid)': lambda lo, hi, p: at(.85 - .45 * p)(lo, hi, p),
       'soft  1.0 -> .40 by P(valid)': lambda lo, hi, p: at(1.0 - .60 * p)(lo, hi, p),
       'soft  1.0 -> .25 by P(valid)': lambda lo, hi, p: at(1.0 - .75 * p)(lo, hi, p)}
print(spec, '| classifier: hold pieces called train %.3f, V2 pieces called valid %.3f' % (float((ph[fx_hj.RH == 3] < .5).mean()), float((pv[v2[RV[v2] == 3]] >= .5).mean())))
ref = None
for name, fn in pol.items():
    h = score(fn, 'hold'); v = score(fn, 'v2')
    if name == 'fixed .68': ref = (h, v)
    print(f'  {name:40s} hold r3 {h:.5f}   V2 r3 {v:.5f}')
print('  differences to fixed .68 (1e-4):')
for name, fn in pol.items():
    h = score(fn, 'hold'); v = score(fn, 'v2'); print(f'  {name:40s} hold {1e4 * (h - ref[0]):+6.1f}   V2 {1e4 * (v - ref[1]):+6.1f}   mean {1e4 * ((h - ref[0]) + (v - ref[1])) / 2:+6.1f}')
