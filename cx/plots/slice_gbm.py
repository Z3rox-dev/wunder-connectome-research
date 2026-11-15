"""Slice discovery, step 3: multi-descriptor corrections, cross-fitted by sequence half.
 base   = per-regime affine readout of p (fit half -> apply half)
 G-int  = + shallow GBM intercept a(s)   on residual r = y - base   (weight |y|)
 G-slp  = + shallow GBM slope     f(s)   with y ~ base + p*f(s)      (target r/p, weight |y| p^2)
 G-full = shallow GBM on [p, descriptors] with init_score = base (free form)
 G-mono = same, monotone increasing in p_t
Checked (a) train-only base: V1->V2 and V2->V1; (b) production package RT52lite on V2 (trained with V1): 2-fold within V2.
argv: feats npz, mode ('base' | 'prod')."""
import sys, numpy as np, lightgbm as lgb
Z = np.load(sys.argv[1]); MODE = sys.argv[2]
F = Z['F'].astype(np.float32); names = list(Z['names']); y = np.clip(Z['y'], -2, 2).astype(np.float64)
reg = Z['reg'].astype(np.int64); seq = Z['seq'].astype(np.int64); cl = Z['cl']; half = Z['half'].astype(np.int64)
if MODE == 'base':
    p = np.clip(Z['p'], -2, 2).astype(np.float64); keep = np.ones(len(y), bool)
else:
    keep = half == 1     # clean in-period proxy (train + V1x3 students, never saw V2); NOT pkg_RT52lite_v2 (its F step saw V2: V2 .7186 in-sample)
    F, y, reg, seq, cl = F[keep], y[keep], reg[keep], seq[keep], cl[keep]
    src = ['STLT_s96', 'STLT_s197']
    p = np.clip(sum(np.load(f'/dev/shm/q_{q}.npz')['v'][seq, Z['row'][keep]].astype(np.float64) for q in src) / len(src), -2, 2)
    for t in range(2):          # p-derived descriptors re-expressed with the production prediction
        F[:, names.index(f'p{t}')] = p[:, t]; F[:, names.index(f'ap{t}')] = np.abs(p[:, t])
    F[:, names.index('psum')] = p.sum(1); F[:, names.index('pdiff')] = p[:, 0] - p[:, 1]
    rs = np.random.RandomState(7); us = np.unique(seq); fl = rs.rand(seq.max() + 1) < .5
    half = fl[seq].astype(np.int64)
N = len(y); W = np.abs(y); H = [half == 0, half == 1]
Xf = np.c_[F, reg, cl].astype(np.float32); fn = names + ['reg', 'cl']
print(MODE, 'rows', N, 'halves', H[0].sum(), H[1].sum(), flush=True)

def wp(yy, pp, ww):
    s = ww.sum(); my = (ww * yy).sum() / s; mp = (ww * pp).sum() / s
    return (ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum())
def score(P, k, sub=None):
    k = k if sub is None else k & sub
    return np.mean([wp(y[k, t], P[k, t], W[k, t]) for t in range(2)])
def regscores(P, k): return np.array([score(P, k)] + [score(P, k, reg == g) for g in range(4)] + [score(P, k, (reg == 3) & (cl != 1))])
LAB = ['all', 'r0', 'r1', 'r2', 'r3', 'r3noc1']
fmt = lambda d: ' '.join(f'{l} {v:+.5f}' for l, v in zip(LAB, d))

Pb = np.zeros_like(p)
for h in range(2):
    for t in range(2):
        for g in range(4):
            kf = H[h] & (reg == g); ka = H[1 - h] & (reg == g); w = W[kf, t]
            A = np.c_[np.ones(kf.sum()), p[kf, t]]; co = np.linalg.lstsq(A * np.sqrt(w)[:, None], y[kf, t] * np.sqrt(w), rcond=None)[0]
            Pb[ka, t] = co[0] + co[1] * p[ka, t]
raw = {h: regscores(p, H[1 - h]) for h in range(2)}; bas = {h: regscores(Pb, H[1 - h]) for h in range(2)}
for h in range(2): print(f'fit {h}->{1-h}: raw ' + ' '.join(f'{l} {v:.4f}' for l, v in zip(LAB, raw[h])) + f'\n   regaff vs raw: {fmt(bas[h]-raw[h])}', flush=True)

PAR = dict(objective='l2', num_leaves=8, max_depth=3, learning_rate=.03, min_data_in_leaf=5000, lambda_l2=100., feature_fraction=.7,
           bagging_fraction=.5, bagging_freq=1, verbose=-1, num_threads=12, max_bin=63)
ROUNDS = [25, 50, 100, 200, 400]
pi = {t: fn.index(f'p{t}') for t in range(2)}
for var in ['G-int', 'G-slp', 'G-full', 'G-mono']:
    out = {h: {r: Pb.copy() for r in ROUNDS} for h in range(2)}; imp = np.zeros(len(fn))
    for h in range(2):
        kf, ka = H[h], H[1 - h]
        for t in range(2):
            r = y[kf, t] - Pb[kf, t]
            par = dict(PAR)
            if var == 'G-int':
                ds = lgb.Dataset(Xf[kf], r, weight=W[kf, t], free_raw_data=False)
            elif var == 'G-slp':
                pp = p[kf, t]; ok = np.abs(pp) > .02
                tgt = np.clip(r[ok] / pp[ok], -5, 5); ds = lgb.Dataset(Xf[kf][ok], tgt, weight=W[kf, t][ok] * pp[ok] ** 2, free_raw_data=False)
            else:
                ds = lgb.Dataset(Xf[kf], y[kf, t], weight=W[kf, t], init_score=Pb[kf, t], free_raw_data=False)
                if var == 'G-mono':
                    mc = [0] * len(fn); mc[pi[t]] = 1; par.update(monotone_constraints=mc, monotone_constraints_method='advanced')
            bst = lgb.train(par, ds, num_boost_round=max(ROUNDS))
            imp += bst.feature_importance('gain')
            for rr in ROUNDS:
                d = bst.predict(Xf[ka], num_iteration=rr)
                out[h][rr][ka, t] = Pb[ka, t] + (p[ka, t] * d if var == 'G-slp' else d)
    for rr in ROUNDS:
        g = [regscores(out[h][rr], H[1 - h]) - bas[h] for h in range(2)]
        print(f'{var:6s} rounds {rr:3d}  fit0->1 {fmt(g[0])} | fit1->0 {fmt(g[1])}', flush=True)
    o = np.argsort(-imp)[:10]; print('   top gain features:', ', '.join(f'{fn[j]} {imp[j]/imp.sum():.2f}' for j in o), flush=True)
