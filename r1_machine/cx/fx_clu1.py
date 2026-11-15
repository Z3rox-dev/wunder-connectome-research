"""r3 sub-markets (clusters c0 / c1 / c2) against the period state: cross-tabulation, and per cluster the honest effect of the readout (w15 1.0 vs .4) and of the GLA version (kd 7.5 vs kd 30).
usage: fx_clu1.py RG GLA_T GLA_V"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj, fbm
from common import splits
from sklearn.linear_model import LogisticRegression
RGN, GT, GV = sys.argv[1:4]; D = '/workspace/cx/data/'
CT = np.load(D + 'lt_cluster_train.npy'); CV = np.load(D + 'lt_cluster_valid.npy'); print('cluster arrays', CT.shape, np.unique(CT, return_counts=True), CV.shape, np.unique(CV, return_counts=True))
Z = np.load('/dev/shm/fx_period3_r3.npz'); FT, FV, it, iv, NS = Z['FT'], Z['FV'], Z['it'], Z['iv'], Z['NS']
sp = splits(); fit = set(sp['fit'].tolist()); v1 = set(sp['v1'].tolist()); a = np.array([i in fit for i in it]); b = np.array([i in v1 for i in iv])
X = np.concatenate([FT[3][a], FV[3][b]]); y = np.concatenate([np.zeros(a.sum()), np.ones(b.sum())]); mu = X.mean(0); sd = X.std(0) + 1e-6
m = LogisticRegression(C=0.03, class_weight='balanced', max_iter=5000).fit((X - mu) / sd, y); PT = m.predict_proba((FT[3] - mu) / sd)[:, 1]; PV = m.predict_proba((FV[3] - mu) / sd)[:, 1]
posT = {int(s): j for j, s in enumerate(it)}; posV = {int(s): j for j, s in enumerate(iv)}
print('train r3 sequences by cluster:', np.bincount(CT[it][CT[it] >= 0], minlength=3).tolist(), ' valid r3:', np.bincount(CV[iv][CV[iv] >= 0], minlength=3).tolist())
for nm, C_, P_, ids in (('all train r3', CT, PT, it), ('all valid r3', CV, PV, iv)):
    c = C_[ids]; print(f'{nm}: share recognised as valid-like at 3000 rows, by cluster:', ' '.join(f'c{k} {float((P_[c == k] >= .5).mean()):.3f} (n={int((c == k).sum())})' for k in range(3)))
W0, W1 = .4, 1.0; WARM = 99
def ld(pref, n, idx):
    lo = np.asarray(np.load(pref + n + '.npy', mmap_mode='r')[idx], np.float32); hi = np.asarray(np.load(pref + n + '_y10.npy', mmap_mode='r')[idx], np.float32); return lo, (hi - lo) / (W1 - W0)
def acc(p, yy, ww):
    S = np.zeros((2, 6))
    for k in (0, 1):
        w_ = ww[k]; pp = np.clip(p[:, k], -2, 2).astype(np.float64); y_ = yy[:, k].astype(np.float64); S[k] = [w_.sum(), (w_ * pp).sum(), (w_ * y_).sum(), (w_ * pp * pp).sum(), (w_ * y_ * y_).sum(), (w_ * pp * y_).sum()]
    return S
def fin(S):
    r = []
    for k in (0, 1):
        s, sp_, sy, spp, syy, spy = S[k]; cov = spy / s - sp_ * sy / s ** 2; r.append(cov / np.sqrt((spp / s - (sp_ / s) ** 2) * (syy / s - (sy / s) ** 2)))
    return float(np.mean(r))
CFG = {'fixed .68 GLA-V': (.68, 'V'), 'w 1.0 GLA-V': (1.0, 'V'), 'w .4 GLA-V': (.4, 'V'), 'w .68 GLA-T': (.68, 'T'), 'w 1.0 GLA-T': (1.0, 'T'), 'w .4 GLA-T': (.4, 'T')}
def run(pref, idx, yy, ww):
    rl, rd = ld(pref, RGN, idx); G = {'T': ld(pref, GT, idx), 'V': ld(pref, GV, idx)}; out = {}
    for n, (w, g) in CFG.items():
        c = w - W0; out[n] = acc(.45 * (rl + c * rd) + .55 * (G[g][0] + c * G[g][1]), yy, ww)
    return out
yb, wb, _ = fx_hj.base(); RES = {'hold': [], 'V2': []}; CL = {'hold': [], 'V2': []}; ST = {'hold': [], 'V2': []}
for j in np.where(fx_hj.RH == 3)[0]:
    s = int(fx_hj.HOLD[j]); ww = [np.abs(yb[j][:, k]).astype(np.float64) * wb[j] for k in (0, 1)]; RES['hold'].append(run('/workspace/pred_hold/T_', j, yb[j], ww)); CL['hold'].append(int(CT[s])); ST['hold'].append(PT[posT[s]] >= .5)
Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r'); v2 = np.sort(fbm.V2)
for s in v2[fbm.RV[v2] == 3]:
    s = int(s); yy = np.clip(np.asarray(Y[s], np.float32), -2, 2); mm = np.asarray(M[s]).astype(np.float64).copy(); mm[:WARM] = 0; ww = [np.abs(yy[:, k]).astype(np.float64) * mm for k in (0, 1)]
    RES['V2'].append(run(fbm.PRED, s, yy, ww)); CL['V2'].append(int(CV[s])); ST['V2'].append(PV[posV[s]] >= .5)
rs = np.random.RandomState(3)
for J in ('hold', 'V2'):
    cl = np.array(CL[J]); st = np.array(ST[J]); R = {n: np.array([r[n] for r in RES[J]]) for n in CFG}; print(f'\n== {J}: r3 sequences {len(cl)}; by cluster {np.bincount(cl, minlength=3).tolist()}; recognised valid-like {int(st.sum())}; cross-tab (cluster x valid-like): ' + ' '.join(f'c{k}: {int(((cl == k) & st).sum())}/{int((cl == k).sum())}' for k in range(3)))
    groups = [('all', np.ones(len(cl), bool))] + [(f'c{k}', cl == k) for k in range(3)] + [('train-like', ~st), ('valid-like', st)] + [(f'c{k} train-like', (cl == k) & ~st) for k in range(3)] + [(f'c{k} valid-like', (cl == k) & st) for k in range(3)]
    print(f"  {'group':16s} {'n':>4s} {'wshare':>7s} {'level':>8s} | {'w15 1.0 - .4':>16s} | {'GLA T - V (w .68)':>18s} | {'best of 4: (1.0,T) (1.0,V) (.4,T) (.4,V) vs fixed .68 GLA-V':>40s}")
    tot = R['fixed .68 GLA-V'][:, 0, 0].sum()
    for gn, q in groups:
        if q.sum() < 5: continue
        ix = np.where(q)[0]; B = 200; bi = ix[rs.randint(0, len(ix), (B, len(ix)))]
        def d(a_, b_):
            v = fin(R[a_][ix].sum(0)) - fin(R[b_][ix].sum(0)); sdv = np.std([fin(R[a_][bb].sum(0)) - fin(R[b_][bb].sum(0)) for bb in bi]); return f'{1e4 * v:+7.1f} ({1e4 * sdv:5.1f})'
        print(f"  {gn:16s} {len(ix):4d} {R['fixed .68 GLA-V'][ix, 0, 0].sum() / tot:7.3f} {fin(R['fixed .68 GLA-V'][ix].sum(0)):8.4f} | {d('w 1.0 GLA-V', 'w .4 GLA-V'):>16s} | {d('w .68 GLA-T', 'fixed .68 GLA-V'):>18s} | " + '  '.join(d(n, 'fixed .68 GLA-V') for n in ('w 1.0 GLA-T', 'w 1.0 GLA-V', 'w .4 GLA-T', 'w .4 GLA-V')))
