"""State-dependent readout AND pair weight on r3 (honest twins RG = A, GLA = B; files at w15 0.4 and 1.0).  Policy per stage: (w15, share of A) for train-like and for valid-like sequences.
usage: fx_prsim5.py A B"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj, fbm
from common import splits
from sklearn.linear_model import LogisticRegression
A, Bn = sys.argv[1], sys.argv[2]
Z = np.load('/dev/shm/fx_period3_r3.npz'); FT, FV, it, iv, NS = Z['FT'], Z['FV'], Z['it'], Z['iv'], Z['NS']
sp = splits(); fit = set(sp['fit'].tolist()); v1 = set(sp['v1'].tolist()); a = np.array([i in fit for i in it]); b = np.array([i in v1 for i in iv])
PT = np.zeros((len(NS), len(it))); PV = np.zeros((len(NS), len(iv)))
for k in range(len(NS)):
    X = np.concatenate([FT[k][a], FV[k][b]]); y = np.concatenate([np.zeros(a.sum()), np.ones(b.sum())]); mu = X.mean(0); sd = X.std(0) + 1e-6
    m = LogisticRegression(C=0.03, class_weight='balanced', max_iter=5000).fit((X - mu) / sd, y); PT[k] = m.predict_proba((FT[k] - mu) / sd)[:, 1]; PV[k] = m.predict_proba((FV[k] - mu) / sd)[:, 1]
posT = {int(s): j for j, s in enumerate(it)}; posV = {int(s): j for j, s in enumerate(iv)}; W0, W1 = 0.4, 1.0; L = 20000; WARM = 99; EDG = [0] + [int(n) for n in NS[1:]] + [L]
def four(pref, idx): return [np.asarray(np.load(pref + n + s + '.npy', mmap_mode='r')[idx], np.float32) for n in (A, Bn) for s in ('', '_y10')]      # A lo, A hi, B lo, B hi
def pred(F, pk, pol):
    (wt, at), (wv, av) = pol; out = np.zeros((L, 2), np.float32)
    for k in range(len(NS)):
        w, sa = (wv, av) if pk[k] >= .5 else (wt, at); f = (w - W0) / (W1 - W0); sl = slice(EDG[k], EDG[k + 1])
        out[sl] = sa * (F[0][sl] + f * (F[1][sl] - F[0][sl])) + (1 - sa) * (F[2][sl] + f * (F[3][sl] - F[2][sl]))
    return np.clip(out, -2, 2)
def acc(S, p, yy, ww):
    for k in (0, 1):
        w_ = ww[k]; pp = p[:, k].astype(np.float64); y_ = yy[:, k].astype(np.float64); S[k] += [w_.sum(), (w_ * pp).sum(), (w_ * y_).sum(), (w_ * pp * pp).sum(), (w_ * y_ * y_).sum(), (w_ * pp * y_).sum()]
def fin(S):
    r = []
    for k in (0, 1):
        s, sp_, sy, spp, syy, spy = S[k]; cov = spy / s - sp_ * sy / s ** 2; r.append(cov / np.sqrt((spp / s - (sp_ / s) ** 2) * (syy / s - (sy / s) ** 2)))
    return float(np.mean(r))
pols = {'fixed .68, .45/.55': ((.68, .45), (.68, .45)), 'state readout 1.0/.40, .45/.55': ((1.0, .45), (.40, .45))}
for at in (.25, .45, .65):
    for av in (.0, .25, .45, .65, 1.0):
        if (at, av) != (.45, .45): pols['state readout, RG share train %.2f / valid %.2f' % (at, av)] = ((1.0, at), (.40, av))
SH = {n: np.zeros((2, 6)) for n in pols}; SV = {n: np.zeros((2, 6)) for n in pols}; yb, wb, _ = fx_hj.base()
for j in np.where(fx_hj.RH == 3)[0]:
    s = int(fx_hj.HOLD[j]); F = four(fx_hj.PH + 'T_', j); ww = [np.abs(yb[j][:, k]).astype(np.float64) * wb[j] for k in (0, 1)]
    for n, pol in pols.items(): acc(SH[n], pred(F, PT[:, posT[s]], pol), yb[j], ww)
Y = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r'); v2 = np.sort(fbm.V2)
for s in v2[fbm.RV[v2] == 3]:
    s = int(s); F = four(fbm.PRED, s); yy = np.clip(np.asarray(Y[s], np.float32), -2, 2); m = np.asarray(M[s]).astype(np.float64).copy(); m[:WARM] = 0; ww = [np.abs(yy[:, k]).astype(np.float64) * m for k in (0, 1)]
    for n, pol in pols.items(): acc(SV[n], pred(F, PV[:, posV[s]], pol), yy, ww)
h0, v0 = fin(SH['fixed .68, .45/.55']), fin(SV['fixed .68, .45/.55']); print(A, '+', Bn, '| differences to fixed .68 in 1e-4')
for n in pols: h, v = fin(SH[n]), fin(SV[n]); print(f'  {n:52s} hold {1e4 * (h - h0):+6.1f}   V2 {1e4 * (v - v0):+6.1f}')
