"""Scored rows, binary targets (direction / run), honest belief of a base model as conditioning: does a GROUP of candidate features add information?
usage: python lvl7.py REG BASEFILE GROUPNAME=prefix_or_list [...] [--split v2|all] [--minage A]
   feature group = comma list of names or a prefix ending with * ; every group is tested ON TOP of belief + ctrl; 4-fold by sequence, bootstrap over sequences."""
import numpy as np, lightgbm as lgb, sys, os, time
from sklearn.metrics import roc_auc_score
REG = int(sys.argv[1]); BASE = sys.argv[2]; SPLIT = sys.argv[sys.argv.index('--split') + 1] if '--split' in sys.argv else 'v2'; MINAGE = float(sys.argv[sys.argv.index('--minage') + 1]) if '--minage' in sys.argv else 0
d = np.load(f'/dev/shm/lvl/r{REG}.npz'); seq = d['seq']; row = d['row']; F = d['F']; y = np.clip(d['y'].astype(np.float64), -2, 2); FN = list(d['names'])
for extra in os.environ.get('LVL_EXTRA', 'ob').split(','):
    fe = f'/dev/shm/lvl/r{REG}_{extra}.npz'
    if extra and os.path.exists(fe): e_ = np.load(fe); F = np.concatenate([F, e_['F']], 1); FN = FN + list(e_['names']); print('extra features', fe, e_['F'].shape, flush=True)
r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); V2 = np.sort(vp[936:])
use = np.isin(seq, V2) if SPLIT == 'v2' else np.ones(len(seq), bool)
seq = seq[use]; row = row[use]; F = F[use]; y = y[use]
P = np.load(BASE, mmap_mode='r'); p = np.zeros((len(seq), 2), np.float32)
for s in np.unique(seq): i = seq == s; p[i] = np.asarray(P[s]).astype(np.float32)[row[i]]
us = np.unique(seq); si = np.searchsorted(us, seq); age = np.expm1(F[:, FN.index('age')])
CTRLN = ['age', 'lvb', 'lva', 'imb', 'spread', 'mv1', 'mv2', 'mv3', 'mv4', 'zig', 'net8', 'net32']; ci = [FN.index(n) for n in CTRLN]
B = np.concatenate([p, p[:, :1] - p[:, 1:], p[:, :1] + p[:, 1:], F[:, ci]], 1); nb = ['p0', 'p1', 'pd', 'ps'] + CTRLN
groups = {}
for a in sys.argv[3:]:
    if '=' not in a or a.startswith('--'): continue
    g, spec = a.split('=', 1); groups[g] = [n for n in FN if any(n.startswith(q[:-1]) for q in spec.split(','))] if spec.endswith('*') else spec.split(',')
rs = np.random.RandomState(1); fold = rs.permutation(len(us)) % 4; fo = fold[si]
par = dict(objective='binary', learning_rate=.03, num_leaves=15, min_data_in_leaf=5000, feature_fraction=.8, bagging_fraction=.6, bagging_freq=1, lambda_l2=50.0, num_threads=24, verbose=-1)
dd = y[:, 0] - y[:, 1]; targets = {'direction': ((dd > 0).astype(np.float64), dd != 0), 'run': ((y.max(1) > 1e-6).astype(np.float64), np.ones(len(dd), bool))}
print(f'r{REG} {os.path.basename(BASE)} split {SPLIT}: scored rows {len(seq)}, seq {len(us)}; rows with age >= 150: {(age >= 150).mean():.3f}, >= 300: {(age >= 300).mean():.3f}', flush=True)
def fit(X, nm, t, ok):
    oof = np.zeros(len(t)); imp = np.zeros(len(nm))
    for f in range(4):
        tr = (fo != f) & ok; b = lgb.train(par, lgb.Dataset(X[tr].astype(np.float32), label=t[tr], feature_name=nm), num_boost_round=250); oof[fo == f] = b.predict(X[fo == f].astype(np.float32)); imp += b.feature_importance('gain')
    return oof, imp / imp.sum()
def ll(t, o): return -(t * np.log(np.clip(o, 1e-6, 1)) + (1 - t) * np.log(np.clip(1 - o, 1e-6, 1)))
def boot(a, b_, ok, sub):
    m = ok & sub; A = np.bincount(si, weights=(b_ - a) * m, minlength=len(us)); c = np.bincount(si, weights=m.astype(float), minlength=len(us)); r2 = np.random.RandomState(2); v = []
    for _ in range(400): i = r2.randint(0, len(us), len(us)); v.append(A[i].sum() / max(c[i].sum(), 1))
    return np.mean(v), np.std(v)
SUB = {'all': np.ones(len(age), bool), 'age<20': age < 20, '20-150': (age >= 20) & (age < 150), '150-500': (age >= 150) & (age < 500), '>=500': age >= 500}
for tn, (t, ok) in targets.items():
    if MINAGE: ok = ok & (age >= MINAGE)
    from sklearn.linear_model import LogisticRegression
    ol = np.zeros(len(t)); og = np.zeros(len(t))
    for f in range(4):
        tr = (fo != f) & ok; lr_ = LogisticRegression(max_iter=200).fit(p[tr], t[tr]); ol[fo == f] = lr_.predict_proba(p[fo == f])[:, 1]
    og, _ = fit(B[:, :4], nb[:4], t, ok)
    print(f'    baselines for {tn}: LOGISTIC on (p0, p1) AUC {roc_auc_score(t[ok], ol[ok]):.4f} logloss {ll(t, ol)[ok].mean():.5f} | GBM on (p0, p1, pd, ps) AUC {roc_auc_score(t[ok], og[ok]):.4f} logloss {ll(t, og)[ok].mean():.5f}', flush=True)
    o0, _ = fit(B, nb, t, ok); l0 = ll(t, o0); print(f'--- {tn}: base rate {t[ok].mean():.3f}; belief+ctrl logloss {l0[ok].mean():.5f} AUC {roc_auc_score(t[ok], o0[ok]):.4f}  | AUC by age ' + ' '.join(f'{k} {roc_auc_score(t[ok & v], o0[ok & v]):.4f}' for k, v in SUB.items() if (ok & v).sum() > 3000 and 0 < t[ok & v].mean() < 1), flush=True)
    for g, names in groups.items():
        gi = [FN.index(n) for n in names]; t0 = time.time(); o1, imp = fit(np.concatenate([B, F[:, gi]], 1), nb + names, t, ok); l1 = ll(t, o1); top = np.argsort(-imp)[:6]
        print(f'  + {g:10s} ({len(names):2d} feat, {time.time() - t0:.0f}s) AUC {roc_auc_score(t[ok], o1[ok]):.4f} | logloss change (negative = information): ' + '  '.join(f'{k} {boot(l0, l1, ok, v)[0]:+.5f}+-{boot(l0, l1, ok, v)[1]:.5f}' for k, v in SUB.items() if (ok & v).sum() > 3000) + '  | top: ' + ', '.join(f'{(nb + names)[i]} {imp[i]:.2f}' for i in top), flush=True)
