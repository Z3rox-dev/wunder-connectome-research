"""State router between two minGRU pairs on r0 (honest twins): prediction = s * P + (1 - s) * G_state, s = .85 for young quotes (< 100 rows) and 0 otherwise (the package gate),
G_T = .65 AT + .35 CT on sequences recognised as train-like, G_V = .65 AV + .35 CV on valid-like ones (classifier fit vs V1 on the sequence's own rows, stages 99 / 400 / 1000 / 3000).
usage: fx_prsim8.py P AT CT AV CV"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj, fbm
from common import splits
from sklearn.linear_model import LogisticRegression
Pn, ATn, CTn, AVn, CVn = sys.argv[1:6]; R = 0
Z = np.load('/dev/shm/fx_period3_r0.npz'); FT, FV, it, iv, NS = Z['FT'], Z['FV'], Z['it'], Z['iv'], Z['NS']
sp = splits(); fit = set(sp['fit'].tolist()); v1 = set(sp['v1'].tolist()); hold = set(sp['hold'].tolist()); v2s = set(sp['v2'].tolist())
a = np.array([i in fit for i in it]); b = np.array([i in v1 for i in iv]); h_ = np.array([i in hold for i in it]); c_ = np.array([i in v2s for i in iv])
PT = np.zeros((len(NS), len(it))); PV = np.zeros((len(NS), len(iv)))
for k in range(len(NS)):
    X = np.concatenate([FT[k][a], FV[k][b]]); y = np.concatenate([np.zeros(a.sum()), np.ones(b.sum())]); mu = X.mean(0); sd = X.std(0) + 1e-6
    m = LogisticRegression(C=0.03, class_weight='balanced', max_iter=5000).fit((X - mu) / sd, y); PT[k] = m.predict_proba((FT[k] - mu) / sd)[:, 1]; PV[k] = m.predict_proba((FV[k] - mu) / sd)[:, 1]
    print(f'r0 classifier, first {int(NS[k]):5d} rows: hold recognised as train {float((PT[k][h_] < .5).mean()):.3f}   V2 recognised as valid {float((PV[k][c_] >= .5).mean()):.3f}')
posT = {int(s): j for j, s in enumerate(it)}; posV = {int(s): j for j, s in enumerate(iv)}; L = 20000; WARM = 99; EDG = [0] + [int(n) for n in NS[1:]] + [L]
def pred(P, GT, GV, young, pk, mode, stages=4):
    s = np.where(young, .85, 0.).astype(np.float32)[:, None]
    if mode == 'T': G = GT
    elif mode == 'V': G = GV
    elif mode == 'avg': G = .5 * (GT + GV)
    else:
        G = np.empty_like(GT)
        for k in range(len(NS)):
            sl = slice(EDG[k], EDG[k + 1]); G[sl] = GV[sl] if pk[min(k, stages - 1)] >= .5 else GT[sl]
    return np.clip(s * P + (1 - s) * G, -2, 2)
def acc(S, p, yy, ww):
    for k in (0, 1):
        w_ = ww[k]; pp = p[:, k].astype(np.float64); y_ = yy[:, k].astype(np.float64); S[k] += [w_.sum(), (w_ * pp).sum(), (w_ * y_).sum(), (w_ * pp * pp).sum(), (w_ * y_ * y_).sum(), (w_ * pp * y_).sum()]
def fin(S):
    r = []
    for k in (0, 1):
        s, sp_, sy, spp, syy, spy = S[k]; cov = spy / s - sp_ * sy / s ** 2; r.append(cov / np.sqrt((spp / s - (sp_ / s) ** 2) * (syy / s - (sy / s) ** 2)))
    return float(np.mean(r))
pols = {'pair T everywhere (package)': ('T', 4), 'pair V everywhere': ('V', 4), 'average of the two pairs': ('avg', 4), 'router T / V (updated to 3000)': ('R', 4), 'router, fixed at 1000': ('R', 3), 'router, fixed at 99': ('R', 1)}
SH = {n: [] for n in pols}; SV = {n: [] for n in pols}; yb, wb, cell = fx_hj.base(); PH = '/workspace/pred_hold/T_'
ld = lambda pref, n: np.load(pref + n + '.npy', mmap_mode='r'); F = [ld(PH, n) for n in (Pn, ATn, CTn, AVn, CVn)]
for j in np.where(fx_hj.RH == R)[0]:
    s = int(fx_hj.HOLD[j]); P, AT, CT, AV, CV = [np.asarray(f[j], np.float32) for f in F]; GT = .65 * AT + .35 * CT; GV = .65 * AV + .35 * CV; young = cell[j] <= 1; ww = [np.abs(yb[j][:, k]).astype(np.float64) * wb[j] for k in (0, 1)]
    for n, (mode, st) in pols.items(): S_ = np.zeros((2, 6)); acc(S_, pred(P, GT, GV, young, PT[:, posT[s]], mode, st), yb[j], ww); SH[n].append(S_)
Y = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r'); AG = fbm.age_all(); v2 = np.sort(fbm.V2); F = [ld(fbm.PRED, n) for n in (Pn, ATn, CTn, AVn, CVn)]
for s in v2[fbm.RV[v2] == R]:
    s = int(s); P, AT, CT, AV, CV = [np.asarray(f[s], np.float32) for f in F]; GT = .65 * AT + .35 * CT; GV = .65 * AV + .35 * CV; young = np.asarray(AG[s]) < 100
    yy = np.clip(np.asarray(Y[s], np.float32), -2, 2); m = np.asarray(M[s]).astype(np.float64).copy(); m[:WARM] = 0; ww = [np.abs(yy[:, k]).astype(np.float64) * m for k in (0, 1)]
    for n, (mode, st) in pols.items(): S_ = np.zeros((2, 6)); acc(S_, pred(P, GT, GV, young, PV[:, posV[s]], mode, st), yy, ww); SV[n].append(S_)
SH = {n: np.array(v) for n, v in SH.items()}; SV = {n: np.array(v) for n, v in SV.items()}; ref = 'pair T everywhere (package)'
h0, v0 = fin(SH[ref].sum(0)), fin(SV[ref].sum(0)); print(f'r0: partner {Pn}; pair T = {ATn} / {CTn}; pair V = {AVn} / {CVn} | reference: hold {h0:.5f}  V2 {v0:.5f} | differences in 1e-4 on r0 (bootstrap sd)')
rs = np.random.RandomState(3); B = 300; nh = len(SH[ref]); nv = len(SV[ref]); ih = rs.randint(0, nh, (B, nh)); ivb = rs.randint(0, nv, (B, nv))
for n in pols:
    dh = np.array([fin(SH[n][ih[b_]].sum(0)) - fin(SH[ref][ih[b_]].sum(0)) for b_ in range(B)]); dv = np.array([fin(SV[n][ivb[b_]].sum(0)) - fin(SV[ref][ivb[b_]].sum(0)) for b_ in range(B)])
    print(f'  {n:34s} hold {1e4 * (fin(SH[n].sum(0)) - h0):+6.1f} ({1e4 * dh.std():4.1f})   V2 {1e4 * (fin(SV[n].sum(0)) - v0):+6.1f} ({1e4 * dv.std():4.1f})')
