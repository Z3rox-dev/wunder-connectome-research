"""Direct state-dependent r3 readout: learn w15 of a sequence from the summary statistics of ITS OWN first 99 / 400 / 1000 / 3000 rows by maximising the pooled metric
on honest predictions (twins: hold + V1 + V2 are all unseen).  Compared with the period-classifier policy (1.0 / 0.40) and the fixed readout .68.
Per (sequence, stage, target) sufficient statistics make every policy exact (prediction is linear in w15; clipping at +-2 ignored and checked).
usage: fx_prdir.py TRAIN_SPEC [TEST_SPEC ...]     SPEC = NAME:w+NAME:w  (files NAME.npy at w15 .4 and NAME_y10.npy at w15 1.0, hold under pred_hold/T_)
  the policy is fitted on TRAIN_SPEC (5 folds over hold, V2 kept out) and applied to every spec on the left-out sequences."""
import numpy as np, sys, os
os.environ.setdefault('OMP_NUM_THREADS', '6')
sys.path.insert(0, '/workspace/cx')
import torch
torch.set_num_threads(6)
import fx_hj, fbm
from common import splits
from sklearn.linear_model import LogisticRegression
specs = sys.argv[1:]
def terms_of(spec): return [(t.split(':')[0], float(t.split(':')[1]) if ':' in t else 1.0) for t in spec.split('+')]
Z = np.load('/dev/shm/fx_period3_r3.npz'); FT, FV, it, iv, NS = Z['FT'], Z['FV'], Z['it'], Z['iv'], Z['NS']
posT = {int(s): j for j, s in enumerate(it)}; posV = {int(s): j for j, s in enumerate(iv)}
sp = splits(); fitS = set(sp['fit'].tolist()); v1S = set(sp['v1'].tolist()); v2S = set(sp['v2'].tolist())
L = 20000; WARM = 99; EDG = [0, 400, 1000, 3000, L]; W0, W1 = .4, 1.0; NK = 4
def stats(lo, hi, y, w):
    d = (hi - lo) / (W1 - W0); out = np.zeros((NK, 2, 10))
    for k in range(NK):
        a, b = EDG[k], EDG[k + 1]
        for t in (0, 1):
            ww = w[a:b, t]; l = lo[a:b, t]; dd = d[a:b, t]; yy = y[a:b, t]
            out[k, t] = [ww.sum(), (ww * yy).sum(), (ww * yy * yy).sum(), (ww * l).sum(), (ww * dd).sum(), (ww * l * l).sum(), (ww * l * dd).sum(), (ww * dd * dd).sum(), (ww * l * yy).sum(), (ww * dd * yy).sum()]
    return out
def lo_hi(pref, idx, terms):
    lo = sum(w * np.asarray(np.load(pref + n + '.npy', mmap_mode='r')[idx], np.float64) for n, w in terms); hi = sum(w * np.asarray(np.load(pref + n + '_y10.npy', mmap_mode='r')[idx], np.float64) for n, w in terms); return lo, hi
yb, wb, _ = fx_hj.base(); HJ = [int(j) for j in np.where(fx_hj.RH == 3)[0]]; HS = [int(fx_hj.HOLD[j]) for j in HJ]
Y = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r'); VS = [int(s) for s in iv]
def load_spec(spec):
    terms = terms_of(spec); SH = np.zeros((len(HJ), NK, 2, 10)); SV = np.zeros((len(VS), NK, 2, 10))
    for a, j in enumerate(HJ):
        lo, hi = lo_hi('/workspace/pred_hold/T_', j, terms); y = yb[j].astype(np.float64); w = np.abs(y) * wb[j].astype(np.float64)[:, None]; SH[a] = stats(lo, hi, y, w)
    for a, s in enumerate(VS):
        lo, hi = lo_hi(fbm.PRED, s, terms); y = np.clip(np.asarray(Y[s], np.float64), -2, 2); m = np.asarray(M[s]).astype(np.float64).copy(); m[:WARM] = 0; SV[a] = stats(lo, hi, y, np.abs(y) * m[:, None])
    return SH, SV
def metric(S, w):                          # S (n, NK, 2, 10), w (n, NK) readout -> pooled weighted correlation, mean of the two targets
    c = (w - W0)[:, :, None]; sw = S[..., 0].sum((0, 1)); sy = S[..., 1].sum((0, 1)); syy = S[..., 2].sum((0, 1))
    spp_ = (S[..., 5] + 2 * c * S[..., 6] + c * c * S[..., 7]).sum((0, 1)); sp_ = (S[..., 3] + c * S[..., 4]).sum((0, 1)); spy = (S[..., 8] + c * S[..., 9]).sum((0, 1))
    cov = spy / sw - sp_ * sy / sw ** 2; return float(np.mean(cov / np.sqrt((spp_ / sw - (sp_ / sw) ** 2) * (syy / sw - (sy / sw) ** 2))))
def tmetric(S, w):
    c = (w - W0)[:, :, None]; sw = S[..., 0].sum((0, 1)); sy = S[..., 1].sum((0, 1)); syy = S[..., 2].sum((0, 1))
    spp_ = (S[..., 5] + 2 * c * S[..., 6] + c * c * S[..., 7]).sum((0, 1)); sp_ = (S[..., 3] + c * S[..., 4]).sum((0, 1)); spy = (S[..., 8] + c * S[..., 9]).sum((0, 1))
    cov = spy / sw - sp_ * sy / sw ** 2; return (cov / torch.sqrt((spp_ / sw - (sp_ / sw) ** 2) * (syy / sw - (sy / sw) ** 2))).mean()
# ---- features: per stage, standardised on all r3 sequences (train + valid, no labels), then principal components
FH = np.stack([FT[k][[posT[s] for s in HS]] for k in range(NK)]); FVv = FV.copy()                 # (NK, nH, 448), (NK, nV, 448)
PCS = {}
def feats(K):
    if K in PCS: return PCS[K]
    oh = np.zeros((NK, len(HS), K)); ov = np.zeros((NK, len(VS), K))
    for k in range(NK):
        A = np.concatenate([FT[k], FV[k]]); mu = A.mean(0); sd = A.std(0) + 1e-6; A = (A - mu) / sd; A = np.clip(A, -6, 6)
        if K >= A.shape[1]: P = np.eye(A.shape[1])
        else:
            U, s_, Vt = np.linalg.svd(A - A.mean(0), full_matrices=False); P = Vt[:K].T
        B = A @ P; m2 = B.mean(0); s2 = B.std(0) + 1e-9
        oh[k] = (np.clip((FH[k] - mu) / sd, -6, 6) @ P - m2) / s2; ov[k] = (np.clip((FVv[k] - mu) / sd, -6, 6) @ P - m2) / s2
    PCS[K] = (oh, ov); return PCS[K]
# ---- period classifier (fit vs V1), probabilities for hold and all valid r3 sequences
a_ = np.array([int(i) in fitS for i in it]); b_ = np.array([int(i) in v1S for i in iv]); PH_ = np.zeros((NK, len(HS))); PV_ = np.zeros((NK, len(VS)))
for k in range(NK):
    X = np.concatenate([FT[k][a_], FV[k][b_]]); yy = np.concatenate([np.zeros(a_.sum()), np.ones(b_.sum())]); mu = X.mean(0); sd = X.std(0) + 1e-6
    m = LogisticRegression(C=0.03, class_weight='balanced', max_iter=5000).fit((X - mu) / sd, yy); PH_[k] = m.predict_proba((FH[k] - mu) / sd)[:, 1]; PV_[k] = m.predict_proba((FVv[k] - mu) / sd)[:, 1]
def pol_class(P, wt, wv): return np.where(P.T >= .5, wv, wt)                                       # (n, NK)
def fit_direct(S_groups, F_groups, lam, wlo=0.0, whi=1.35, iters=60):
    """S_groups: list of (n_g, NK, 2, 10); F_groups: list of (NK, n_g, K).  w = clip(.68 + a_k + F b_k).  maximise the sum of the groups' pooled metrics - lam * |b|^2."""
    K = F_groups[0].shape[2]; b = torch.zeros((NK, K), dtype=torch.float64, requires_grad=True); a = torch.zeros(NK, dtype=torch.float64, requires_grad=True)
    St = [torch.tensor(s) for s in S_groups]; Ft = [torch.tensor(f) for f in F_groups]; opt = torch.optim.LBFGS([a, b], lr=1.0, max_iter=iters, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); loss = lam * (b ** 2).sum()
        for s, f in zip(St, Ft):
            w = .68 + a[None, :] + torch.einsum('kni,ki->nk', f, b); w = wlo + (whi - wlo) * torch.sigmoid((w - wlo) / (whi - wlo) * 4 - 2)        # smooth clip, slope 1 at the centre
            loss = loss - 1e4 * tmetric(s, w)
        loss.backward(); return loss
    opt.step(closure); return a.detach().numpy(), b.detach().numpy()
def apply_direct(ab, F, wlo=0.0, whi=1.35):
    a, b = ab; w = .68 + a[None, :] + np.einsum('kni,ki->nk', F, b); return wlo + (whi - wlo) / (1 + np.exp(-((w - wlo) / (whi - wlo) * 4 - 2)))
DATA = {s: load_spec(s) for s in specs}; tr = specs[0]
isv1 = np.array([s in v1S for s in VS]); isv2 = np.array([s in v2S for s in VS]); nH = len(HS); rs = np.random.RandomState(5); fold = rs.permutation(nH) % 5
print('r3 sequences: hold %d, V1 %d, V2 %d' % (nH, isv1.sum(), isv2.sum()), flush=True)
def boot(S, wA, wB, B=300, seed=3):
    r = np.random.RandomState(seed); n = len(S); d = []
    for _ in range(B):
        ix = r.randint(0, n, n); d.append(metric(S[ix], wA[ix]) - metric(S[ix], wB[ix]))
    return float(np.std(d))
def report(name, WH, WV):
    line = f'  {name:34s}'
    for s in specs:
        SH, SV = DATA[s]; fH = np.full((nH, NK), .68); fV = np.full((isv2.sum(), NK), .68)
        dh = metric(SH, WH) - metric(SH, fH); dv = metric(SV[isv2], WV) - metric(SV[isv2], fV)
        line += f' | hold {1e4 * dh:+6.1f} ({1e4 * boot(SH, WH, fH):4.1f}) V2 {1e4 * dv:+6.1f} ({1e4 * boot(SV[isv2], WV, fV):4.1f})'
    print(line, flush=True)
print('specs:', ' | '.join(specs)); print('differences from the fixed readout .68 in 1e-4 on r3 (bootstrap sd); policy fitted on', tr)
for s in specs: print('   fixed .68 level  %-40s hold %.5f  V2 %.5f' % (s, metric(DATA[s][0], np.full((nH, NK), .68)), metric(DATA[s][1][isv2], np.full((isv2.sum(), NK), .68))))
report('classifier 1.00/0.40', pol_class(PH_, 1.0, .4), pol_class(PV_, 1.0, .4)[isv2]); report('classifier 1.15/0.25', pol_class(PH_, 1.15, .25), pol_class(PV_, 1.15, .25)[isv2])
report('all 1.00', np.full((nH, NK), 1.0), np.full((isv2.sum(), NK), 1.0)); report('all 0.40', np.full((nH, NK), .4), np.full((isv2.sum(), NK), .4))
SHt, SVt = DATA[tr]; HASV1 = bool(np.abs(SVt[isv1][..., 3]).sum() > 0); nV2 = int(isv2.sum()); foldv = np.random.RandomState(6).permutation(nV2) % 5; SV2 = SVt[isv2]
print('V1 predictions present:', HASV1, '-> protocol:', 'hold folds + V1 -> V2' if HASV1 else '5 folds over hold and V2 together (V1 files are empty)', flush=True)
for K in (2, 4, 8, 16, 32, 64):
    fh, fv = feats(K); fv2 = fv[:, isv2]
    for lam in (1.0, 3.0, 10.0, 30.0, 100.0):
        WH = np.zeros((nH, NK)); WV = np.zeros((nV2, NK))
        if HASV1:
            for f in range(5):
                q = fold != f; ab = fit_direct([SHt[q], SVt[isv1]], [fh[:, q], fv[:, isv1]], lam); WH[~q] = apply_direct(ab, fh[:, ~q])
            ab = fit_direct([SHt, SVt[isv1]], [fh, fv[:, isv1]], lam); WV = apply_direct(ab, fv2)
        else:
            for f in range(5):
                q = fold != f; qv = foldv != f; ab = fit_direct([SHt[q], SV2[qv]], [fh[:, q], fv2[:, qv]], lam); WH[~q] = apply_direct(ab, fh[:, ~q]); WV[~qv] = apply_direct(ab, fv2[:, ~qv])
        report(f'direct K={K:3d} lam={lam:5.1f}', WH, WV)
