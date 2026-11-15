"""State-dependent GATE on r0 (honest twins): prediction = s * P + (1 - s) * (0.65 A + 0.35 C), with the share s of the WL5 partner P depending on the quote age (young < 100 rows / old)
and on the state recognised from the sequence's own rows (classifier fit vs V1, stages 99 / 400 / 1000 / 3000).  Baseline = the package: s = .85 young, 0 old, for every sequence.
usage: fx_prsim6.py P A C"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj, fbm
from common import splits
from sklearn.linear_model import LogisticRegression
Pn, An, Cn = sys.argv[1:4]; R = 0
Z = np.load('/dev/shm/fx_period3_r0.npz'); FT, FV, it, iv, NS = Z['FT'], Z['FV'], Z['it'], Z['iv'], Z['NS']
sp = splits(); fit = set(sp['fit'].tolist()); v1 = set(sp['v1'].tolist()); a = np.array([i in fit for i in it]); b = np.array([i in v1 for i in iv])
PT = np.zeros((len(NS), len(it))); PV = np.zeros((len(NS), len(iv)))
for k in range(len(NS)):
    X = np.concatenate([FT[k][a], FV[k][b]]); y = np.concatenate([np.zeros(a.sum()), np.ones(b.sum())]); mu = X.mean(0); sd = X.std(0) + 1e-6
    m = LogisticRegression(C=0.03, class_weight='balanced', max_iter=5000).fit((X - mu) / sd, y); PT[k] = m.predict_proba((FT[k] - mu) / sd)[:, 1]; PV[k] = m.predict_proba((FV[k] - mu) / sd)[:, 1]
posT = {int(s): j for j, s in enumerate(it)}; posV = {int(s): j for j, s in enumerate(iv)}; L = 20000; WARM = 99; EDG = [0] + [int(n) for n in NS[1:]] + [L]
def pred(P, G, young, pk, pol):
    (ty, to), (vy, vo) = pol; s = np.zeros(L, np.float32)
    for k in range(len(NS)):
        sy, so = (vy, vo) if pk[k] >= .5 else (ty, to); sl = slice(EDG[k], EDG[k + 1]); s[sl] = np.where(young[sl], sy, so)
    return np.clip(s[:, None] * P + (1 - s[:, None]) * G, -2, 2)
def acc(S, p, yy, ww):
    for k in (0, 1):
        w_ = ww[k]; pp = p[:, k].astype(np.float64); y_ = yy[:, k].astype(np.float64); S[k] += [w_.sum(), (w_ * pp).sum(), (w_ * y_).sum(), (w_ * pp * pp).sum(), (w_ * y_ * y_).sum(), (w_ * pp * y_).sum()]
def fin(S):
    r = []
    for k in (0, 1):
        s, sp_, sy, spp, syy, spy = S[k]; cov = spy / s - sp_ * sy / s ** 2; r.append(cov / np.sqrt((spp / s - (sp_ / s) ** 2) * (syy / s - (sy / s) ** 2)))
    return float(np.mean(r))
base = ((.85, 0.), (.85, 0.)); pols = {'package: .85 young / 0 old': base}
for sy in (.5, .7, 1.0): pols['fixed %.2f young / 0 old' % sy] = ((sy, 0.), (sy, 0.))
for so in (.3, .6): pols['fixed .85 young / %.2f old' % so] = ((.85, so), (.85, so))
for ty, to in ((.85, 0.), (1.0, 0.), (1.0, .3), (1.0, .6), (.85, .3)):
    for vy, vo in ((.85, 0.), (.7, 0.), (.5, 0.), (.3, 0.), (.0, 0.)):
        if (ty, to, vy, vo) != (.85, 0., .85, 0.): pols['train %.2f/%.2f | valid %.2f/%.2f' % (ty, to, vy, vo)] = ((ty, to), (vy, vo))
SH = {n: [] for n in pols}; SV = {n: [] for n in pols}; yb, wb, cell = fx_hj.base()
PH = fx_hj.PH; Pf = np.load(PH + 'T_' + Pn + '.npy', mmap_mode='r'); Af = np.load(PH + 'T_' + An + '.npy', mmap_mode='r'); Cf = np.load(PH + 'T_' + Cn + '.npy', mmap_mode='r')
for j in np.where(fx_hj.RH == R)[0]:
    s = int(fx_hj.HOLD[j]); P = np.asarray(Pf[j], np.float32); G = .65 * np.asarray(Af[j], np.float32) + .35 * np.asarray(Cf[j], np.float32); young = cell[j] <= 1; ww = [np.abs(yb[j][:, k]).astype(np.float64) * wb[j] for k in (0, 1)]
    for n, pol in pols.items(): S_ = np.zeros((2, 6)); acc(S_, pred(P, G, young, PT[:, posT[s]], pol), yb[j], ww); SH[n].append(S_)
Y = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r'); AG = fbm.age_all(); v2 = np.sort(fbm.V2)
Pf = np.load(fbm.PRED + Pn + '.npy', mmap_mode='r'); Af = np.load(fbm.PRED + An + '.npy', mmap_mode='r'); Cf = np.load(fbm.PRED + Cn + '.npy', mmap_mode='r')
for s in v2[fbm.RV[v2] == R]:
    s = int(s); P = np.asarray(Pf[s], np.float32); G = .65 * np.asarray(Af[s], np.float32) + .35 * np.asarray(Cf[s], np.float32); young = np.asarray(AG[s]) < 100
    yy = np.clip(np.asarray(Y[s], np.float32), -2, 2); m = np.asarray(M[s]).astype(np.float64).copy(); m[:WARM] = 0; ww = [np.abs(yy[:, k]).astype(np.float64) * m for k in (0, 1)]
    for n, pol in pols.items(): S_ = np.zeros((2, 6)); acc(S_, pred(P, G, young, PV[:, posV[s]], pol), yy, ww); SV[n].append(S_)
SH = {n: np.array(v) for n, v in SH.items()}; SV = {n: np.array(v) for n, v in SV.items()}; ref = 'package: .85 young / 0 old'
h0, v0 = fin(SH[ref].sum(0)), fin(SV[ref].sum(0)); print(f'r0 gate, partner {Pn} + minGRU pair {An} / {Cn} | package: hold {h0:.5f}  V2 {v0:.5f} | differences in 1e-4 (bootstrap sd)')
rs = np.random.RandomState(3); B = 200; nh = len(SH[ref]); nv = len(SV[ref]); ih = rs.randint(0, nh, (B, nh)); ivb = rs.randint(0, nv, (B, nv)); rows = [(n, 1e4 * (fin(SH[n].sum(0)) - h0), 1e4 * (fin(SV[n].sum(0)) - v0)) for n in pols]
fx = [r for r in rows if not r[0].startswith('train')]; rt = sorted([r for r in rows if r[0].startswith('train')], key=lambda r: -(r[1] + r[2]))[:9]
for n, dh_, dv_ in fx + rt:
    dh = np.array([fin(SH[n][ih[b_]].sum(0)) - fin(SH[ref][ih[b_]].sum(0)) for b_ in range(B)]); dv = np.array([fin(SV[n][ivb[b_]].sum(0)) - fin(SV[ref][ivb[b_]].sum(0)) for b_ in range(B)])
    print(f'  {n:38s} hold {dh_:+6.1f} ({1e4 * dh.std():4.1f})   V2 {dv_:+6.1f} ({1e4 * dv.std():4.1f})   mean {(dh_ + dv_) / 2:+6.1f}')
