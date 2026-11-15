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
pol = {'fixed .68': (lambda p: .68, 1)}
for wt in (.85, 1.0, 1.15, 1.3):
    for wv in (.4, .25, .1, 0.0, -.15):
        pol['hard %.2f/%.2f upd' % (wt, wv)] = ((lambda p, wt=wt, wv=wv: wv if p >= .5 else wt), 4)
for thr in (.3, .4, .6, .7):
    pol['hard 1.00/0.25 upd thr %.1f' % thr] = ((lambda p, thr=thr: .25 if p >= thr else 1.0), 4)
pol['soft 1.00->0.25 upd'] = (lambda p: 1.0 - .75 * p, 4); pol['soft 1.15->0.10 upd'] = (lambda p: 1.15 - 1.05 * p, 4)
pol['hard 1.00/0.25, 99 only'] = (lambda p: .25 if p >= .5 else 1.0, 1); pol['hard 1.00/0.25, upd to 1000'] = (lambda p: .25 if p >= .5 else 1.0, 3)
SH = {n: [] for n in pol}; SV = {n: [] for n in pol}
yb, wb, _ = fx_hj.base()
for j in np.where(fx_hj.RH == 3)[0]:
    s = int(fx_hj.HOLD[j]); lo, hi = lo_hi(fx_hj.PH + 'T_', j); d = (hi - lo) / (W1 - W0); ww = [np.abs(yb[j][:, k]).astype(np.float64) * wb[j] for k in (0, 1)]
    for n, (fn, st) in pol.items(): S_ = np.zeros((2, 6)); acc(S_, np.clip(lo + (wrow(PT[:, posT[s]], fn, st) - W0)[:, None] * d, -2, 2), yb[j], ww); SH[n].append(S_)
Y = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r'); v2 = np.sort(fbm.V2)
for s in v2[fbm.RV[v2] == 3]:
    s = int(s); lo, hi = lo_hi(fbm.PRED, s); d = (hi - lo) / (W1 - W0); yy = np.clip(np.asarray(Y[s], np.float32), -2, 2); m = np.asarray(M[s]).astype(np.float64).copy(); m[:WARM] = 0; ww = [np.abs(yy[:, k]).astype(np.float64) * m for k in (0, 1)]
    for n, (fn, st) in pol.items(): S_ = np.zeros((2, 6)); acc(S_, np.clip(lo + (wrow(PV[:, posV[s]], fn, st) - W0)[:, None] * d, -2, 2), yy, ww); SV[n].append(S_)
SH = {n: np.array(v) for n, v in SH.items()}; SV = {n: np.array(v) for n, v in SV.items()}
h0, v0 = fin(SH['fixed .68'].sum(0)), fin(SV['fixed .68'].sum(0)); print(spec, '| fixed .68: hold r3 %.5f  V2 r3 %.5f | differences in 1e-4 (bootstrap sd)' % (h0, v0))
rs = np.random.RandomState(3); B = 300; nh = len(SH['fixed .68']); nv = len(SV['fixed .68']); ih = rs.randint(0, nh, (B, nh)); ivb = rs.randint(0, nv, (B, nv))
for n in pol:
    h, v = fin(SH[n].sum(0)), fin(SV[n].sum(0))
    dh = np.array([fin(SH[n][ih[b]].sum(0)) - fin(SH['fixed .68'][ih[b]].sum(0)) for b in range(B)]); dv = np.array([fin(SV[n][ivb[b]].sum(0)) - fin(SV['fixed .68'][ivb[b]].sum(0)) for b in range(B)])
    print(f'  {n:30s} hold {1e4 * (h - h0):+6.1f} ({1e4 * dh.std():4.1f})   V2 {1e4 * (v - v0):+6.1f} ({1e4 * dv.std():4.1f})   mean {1e4 * ((h - h0) + (v - v0)) / 2:+6.1f}')
