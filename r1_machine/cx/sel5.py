"""Metric-domain test of a feature group (score units): regularised GBM corrector of an honest belief on the scored rows of V2.
target y_k, init_score p_k, weights |y_k|; 4-fold by sequence; weighted Pearson (official form) for ctrl (belief + standard book state) and ctrl + group, paired bootstrap over sequences.
usage: sel5.py REG BASEFILE GROUP=prefix*|list [GROUP=...]   (env LVL_EXTRA=ob : extra feature files /dev/shm/lvl/r{REG}_{extra}.npz)"""
import numpy as np, lightgbm as lgb, sys, os
REG = int(sys.argv[1]); BASE = sys.argv[2]
d = np.load(f'/dev/shm/lvl/r{REG}.npz'); seq = d['seq']; row = d['row']; F = d['F']; y = np.clip(d['y'].astype(np.float64), -2, 2); FN = list(d['names'])
for extra in os.environ.get('LVL_EXTRA', 'ob').split(','):
    fe = f'/dev/shm/lvl/r{REG}_{extra}.npz'
    if extra and os.path.exists(fe): e_ = np.load(fe); F = np.concatenate([F, e_['F']], 1); FN = FN + list(e_['names'])
r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); V2 = np.sort(vp[936:]); use = np.isin(seq, V2); seq = seq[use]; row = row[use]; F = F[use]; y = y[use]
P = np.load(BASE, mmap_mode='r'); p = np.zeros((len(seq), 2), np.float64)
for s in np.unique(seq): i = seq == s; p[i] = np.clip(np.asarray(P[s]).astype(np.float64)[row[i]], -2, 2)
us = np.unique(seq); si = np.searchsorted(us, seq); fo = (np.random.RandomState(1).permutation(len(us)) % 4)[si]; age = np.expm1(F[:, FN.index('age')])
CTRLN = ['age', 'lvb', 'lva', 'imb', 'spread', 'mv1', 'mv2', 'mv3', 'mv4', 'zig', 'net8', 'net32']; ci = [FN.index(n) for n in CTRLN]
B = np.column_stack([p, p[:, 0] - p[:, 1], p[:, 0] + p[:, 1], F[:, ci]]).astype(np.float32); nb = ['p0', 'p1', 'pd', 'ps'] + CTRLN
groups = {}
for a in sys.argv[3:]:
    g, spec = a.split('=', 1); groups[g] = [n for n in FN if any(n.startswith(q[:-1]) for q in spec.split(','))] if spec.endswith('*') else spec.split(',')
par = dict(objective='regression', learning_rate=.03, num_leaves=8, min_data_in_leaf=4000, feature_fraction=.9, bagging_fraction=.6, bagging_freq=1, lambda_l2=100.0, num_threads=int(os.environ.get('NT', '16')), verbose=-1, extra_trees=True)
ROUNDS = (100, 300, 600)
def fit(Xm, nm):
    o = {r: np.zeros_like(p) for r in ROUNDS}; imp = np.zeros(len(nm))
    for f in range(4):
        tr = fo != f; te = ~tr
        for k in (0, 1):
            b = lgb.train(par, lgb.Dataset(Xm[tr], label=y[tr, k], weight=np.abs(y[tr, k]) + 1e-3, init_score=p[tr, k], feature_name=nm), num_boost_round=max(ROUNDS)); imp += b.feature_importance('gain')
            for r in ROUNDS: o[r][te, k] = np.clip(p[te, k] + b.predict(Xm[te], num_iteration=r), -2, 2)
    return o, imp / imp.sum()
def mom(pp, sub=None):
    out = np.zeros((len(us), 2, 6)); m = np.ones(len(seq)) if sub is None else sub.astype(float)
    for k in (0, 1):
        w = np.abs(y[:, k]) * m; cols = [w, w * y[:, k], w * pp[:, k], w * y[:, k] ** 2, w * pp[:, k] ** 2, w * y[:, k] * pp[:, k]]
        for j, c in enumerate(cols): out[:, k, j] = np.bincount(si, weights=c, minlength=len(us))
    return out
def sc(Mm):
    r = []
    for k in (0, 1):
        s, sy, sp, syy, spp, syp = Mm[:, k].sum(0); cov = syp / s - sy * sp / s ** 2; vy = syy / s - (sy / s) ** 2; vp_ = spp / s - (sp / s) ** 2; r.append(cov / np.sqrt(max(vy * vp_, 1e-30)))
    return float(np.mean(r))
M0 = mom(p); oc, _ = fit(B, nb); r2 = np.random.RandomState(2); BI = [r2.randint(0, len(us), len(us)) for _ in range(400)]
print(f'r{REG} {os.path.basename(BASE)} V2: scored rows {len(seq)}, {len(us)} sequences; belief {sc(M0):.4f}; ctrl corrector ' + '  '.join(f'{r}: {sc(mom(oc[r])):.4f}' for r in ROUNDS), flush=True)
SUB = {'all': None, 'age<20': age < 20, '20-150': (age >= 20) & (age < 150), '>=150': age >= 150}
for g, names in groups.items():
    gi = [FN.index(n) for n in names]; og, imp = fit(np.concatenate([B, F[:, gi]], 1).astype(np.float32), nb + names); top = np.argsort(-imp)[:8]
    for r in ROUNDS:
        line = f'  + {g:8s} ({len(names):2d} feat) {r:3d} rounds: '
        for sn, sub in SUB.items():
            if sub is not None and sub.sum() < 3000: continue
            Mc = mom(oc[r], sub); Mg = mom(og[r], sub); dd = [sc(Mg[i]) - sc(Mc[i]) for i in BI]; line += f'{sn} {sc(Mc):.4f} -> {sc(Mg):.4f} ({np.mean(dd):+.4f}+-{np.std(dd):.4f})  '
        print(line, flush=True)
    print('      top gain: ' + ', '.join(f'{(nb + names)[i]} {imp[i]:.2f}' for i in top), flush=True)
