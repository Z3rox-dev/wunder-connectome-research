"""State-dependent readout, any regime: honest simulation as fx_prsim3.py (classifier trained on fit vs V1 only, stages 99 / 400 / 1000 / 3000 rows; hold and V2 judges of regime R).
Prediction files at w15 = 0.0 (NAME_qlo) and w15 = 1.0 (NAME_qhi).  usage: fx_prsim4.py R W_REF SPEC      SPEC = NAME or NAME:w+NAME:w"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj, fbm
from common import splits
from sklearn.linear_model import LogisticRegression
R = int(sys.argv[1]); WREF = float(sys.argv[2]); spec = sys.argv[3]; terms = [(t.split(':')[0], float(t.split(':')[1]) if ':' in t else 1.0) for t in spec.split('+')]
Z = np.load('/dev/shm/fx_period3_r%d.npz' % R); FT, FV, it, iv, NS = Z['FT'], Z['FV'], Z['it'], Z['iv'], Z['NS']
sp = splits(); fit = set(sp['fit'].tolist()); v1 = set(sp['v1'].tolist()); hold = set(sp['hold'].tolist()); v2s = set(sp['v2'].tolist())
a = np.array([i in fit for i in it]); b = np.array([i in v1 for i in iv]); h = np.array([i in hold for i in it]); c = np.array([i in v2s for i in iv])
PT = np.zeros((len(NS), len(it))); PV = np.zeros((len(NS), len(iv))); accs = []
for k in range(len(NS)):
    X = np.concatenate([FT[k][a], FV[k][b]]); y = np.concatenate([np.zeros(a.sum()), np.ones(b.sum())]); mu = X.mean(0); sd = X.std(0) + 1e-6
    m = LogisticRegression(C=0.03, class_weight='balanced', max_iter=5000).fit((X - mu) / sd, y); PT[k] = m.predict_proba((FT[k] - mu) / sd)[:, 1]; PV[k] = m.predict_proba((FV[k] - mu) / sd)[:, 1]
    accs.append('%d rows %.2f/%.2f' % (NS[k], float((PT[k][h] < .5).mean()), float((PV[k][c] >= .5).mean())))
posT = {int(s): j for j, s in enumerate(it)}; posV = {int(s): j for j, s in enumerate(iv)}; L = 20000; WARM = 99; EDG = [0] + [int(n) for n in NS[1:]] + [L]
def lo_hi(pref, idx):
    lo = sum(w * np.asarray(np.load(pref + n + '_qlo.npy', mmap_mode='r')[idx], np.float32) for n, w in terms); hi = sum(w * np.asarray(np.load(pref + n + '_qhi.npy', mmap_mode='r')[idx], np.float32) for n, w in terms); return lo, hi
def wrow(pk, fn, stages):
    w = np.zeros(L, np.float32)
    for k in range(len(NS)): w[EDG[k]:EDG[k + 1]] = fn(pk[min(k, stages - 1)])
    return w
def acc(S, p, yy, ww):
    for k in (0, 1):
        w_ = ww[k]; pp = p[:, k].astype(np.float64); y_ = yy[:, k].astype(np.float64); S[k] += [w_.sum(), (w_ * pp).sum(), (w_ * y_).sum(), (w_ * pp * pp).sum(), (w_ * y_ * y_).sum(), (w_ * pp * y_).sum()]
def fin(S):
    r = []
    for k in (0, 1):
        s, sp_, sy, spp, syy, spy = S[k]; cov = spy / s - sp_ * sy / s ** 2; r.append(cov / np.sqrt((spp / s - (sp_ / s) ** 2) * (syy / s - (sy / s) ** 2)))
    return float(np.mean(r))
G = (0.0, .15, .35, .55, .75, 1.0); pol = {'fixed %.2f (now)' % WREF: (lambda p: WREF, 1)}
for w in G: pol['fixed %.2f' % w] = ((lambda p, w=w: w), 1)
for wt in G:
    for wv in G:
        if wt != wv: pol['train %.2f / valid %.2f' % (wt, wv)] = ((lambda p, wt=wt, wv=wv: wv if p >= .5 else wt), 4)
SH = {n: [] for n in pol}; SV = {n: [] for n in pol}; yb, wb, _ = fx_hj.base()
for j in np.where(fx_hj.RH == R)[0]:
    s = int(fx_hj.HOLD[j]); lo, hi = lo_hi(fx_hj.PH + 'T_', j); d = hi - lo; ww = [np.abs(yb[j][:, k]).astype(np.float64) * wb[j] for k in (0, 1)]
    for n, (fn, st) in pol.items(): S_ = np.zeros((2, 6)); acc(S_, np.clip(lo + wrow(PT[:, posT[s]], fn, st)[:, None] * d, -2, 2), yb[j], ww); SH[n].append(S_)
Y = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r'); v2 = np.sort(fbm.V2)
for s in v2[fbm.RV[v2] == R]:
    s = int(s); lo, hi = lo_hi(fbm.PRED, s); d = hi - lo; yy = np.clip(np.asarray(Y[s], np.float32), -2, 2); m = np.asarray(M[s]).astype(np.float64).copy(); m[:WARM] = 0; ww = [np.abs(yy[:, k]).astype(np.float64) * m for k in (0, 1)]
    for n, (fn, st) in pol.items(): S_ = np.zeros((2, 6)); acc(S_, np.clip(lo + wrow(PV[:, posV[s]], fn, st)[:, None] * d, -2, 2), yy, ww); SV[n].append(S_)
SH = {n: np.array(v) for n, v in SH.items()}; SV = {n: np.array(v) for n, v in SV.items()}; ref = 'fixed %.2f (now)' % WREF
h0, v0 = fin(SH[ref].sum(0)), fin(SV[ref].sum(0)); print(f'r{R} {spec} | classifier hold->train / V2->valid: ' + ', '.join(accs) + ' | %s: hold %.5f  V2 %.5f | differences in 1e-4 (bootstrap sd)' % (ref, h0, v0))
rs = np.random.RandomState(3); B = 200; nh = len(SH[ref]); nv = len(SV[ref]); ih = rs.randint(0, nh, (B, nh)); ivb = rs.randint(0, nv, (B, nv)); rows = []
for n in pol:
    hh, vv = fin(SH[n].sum(0)), fin(SV[n].sum(0)); rows.append((n, 1e4 * (hh - h0), 1e4 * (vv - v0)))
fx = [r for r in rows if r[0].startswith('fixed')]; rt = sorted([r for r in rows if r[0].startswith('train')], key=lambda r: -(r[1] + r[2]))[:8]
for n, dh_, dv_ in fx + rt:
    dh = np.array([fin(SH[n][ih[b_]].sum(0)) - fin(SH[ref][ih[b_]].sum(0)) for b_ in range(B)]); dv = np.array([fin(SV[n][ivb[b_]].sum(0)) - fin(SV[ref][ivb[b_]].sum(0)) for b_ in range(B)])
    print(f'  {n:26s} hold {dh_:+6.1f} ({1e4 * dh.std():4.1f})   V2 {dv_:+6.1f} ({1e4 * dv.std():4.1f})   mean {(dh_ + dv_) / 2:+6.1f}')
