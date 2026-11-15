"""Scored rows only, binary targets (less heavy-tailed than the weighted regression): (a) sign of t0 - t1 (direction), (b) 'run' = max(t0, t1) > 0 (a winner beyond the touch).
Do level-memory features add to the model's belief?  usage: python lvl6.py REG BASEFILE [--split v2|all]   4-fold by sequence, sequence bootstrap."""
import numpy as np, lightgbm as lgb, sys, os, time
from sklearn.metrics import roc_auc_score
REG = int(sys.argv[1]); BASE = sys.argv[2]; SPLIT = sys.argv[sys.argv.index('--split') + 1] if '--split' in sys.argv else 'v2'
d = np.load(f'/dev/shm/lvl/r{REG}.npz'); seq = d['seq']; row = d['row']; F = d['F']; y = np.clip(d['y'].astype(np.float64), -2, 2); FN = list(d['names'])
r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); V2 = np.sort(vp[936:])
use = np.isin(seq, V2) if SPLIT == 'v2' else np.ones(len(seq), bool); seq = seq[use]; row = row[use]; F = F[use]; y = y[use]
P = np.load(BASE, mmap_mode='r'); p = np.zeros((len(seq), 2), np.float32)
for s in np.unique(seq): i = seq == s; p[i] = np.asarray(P[s]).astype(np.float32)[row[i]]
us = np.unique(seq); si = np.searchsorted(us, seq); cnt = np.bincount(si, minlength=len(us))
CTRLN = ['age', 'lvb', 'lva', 'imb', 'spread', 'mv1', 'mv2', 'mv3', 'mv4', 'zig', 'net8', 'net32']; ci = [FN.index(n) for n in CTRLN]; li = [j for j, n in enumerate(FN) if n not in CTRLN and n not in ('nstay', 'mlogdur')]
B = np.concatenate([p, p[:, :1] - p[:, 1:], p[:, :1] + p[:, 1:]], 1); nb = ['p0', 'p1', 'pd', 'ps']
sets = {'belief': (B, nb), 'belief+ctrl': (np.concatenate([B, F[:, ci]], 1), nb + CTRLN), 'belief+ctrl+level': (np.concatenate([B, F[:, ci], F[:, li]], 1), nb + CTRLN + [FN[j] for j in li])}
rs = np.random.RandomState(1); fold = rs.permutation(len(us)) % 4; fo = fold[si]
par = dict(objective='binary', learning_rate=.03, num_leaves=15, min_data_in_leaf=5000, feature_fraction=.8, bagging_fraction=.6, bagging_freq=1, lambda_l2=50.0, num_threads=24, verbose=-1)
dd = y[:, 0] - y[:, 1]; targets = {'direction (t0 > t1), rows with t0 != t1': ((dd > 0).astype(np.float64), dd != 0), 'run (a winner beyond the touch)': ((y.max(1) > 1e-6).astype(np.float64), np.ones(len(dd), bool))}
print(f'r{REG} {os.path.basename(BASE)} split {SPLIT}: scored rows {len(seq)}, seq {len(us)}', flush=True)
for tn, (t, ok) in targets.items():
    print(f'--- target: {tn}; base rate {t[ok].mean():.4f}', flush=True); oofs = {}
    for tag, (X, nm) in sets.items():
        oof = np.zeros(len(t)); imp = np.zeros(len(nm)); t0 = time.time()
        for f in range(4):
            tr = (fo != f) & ok; te = fo == f; b = lgb.train(par, lgb.Dataset(X[tr].astype(np.float32), label=t[tr], feature_name=nm), num_boost_round=250); oof[te] = b.predict(X[te].astype(np.float32)); imp += b.feature_importance('gain')
        oofs[tag] = oof; l = -(t * np.log(np.clip(oof, 1e-6, 1)) + (1 - t) * np.log(np.clip(1 - oof, 1e-6, 1)))
        o = np.argsort(-imp)[:10]; print(f'{tag:18s} ({len(nm)} feat, {time.time() - t0:.0f}s): logloss {l[ok].mean():.5f}  AUC {roc_auc_score(t[ok], oof[ok]):.5f}   top gain: ' + ', '.join(f'{nm[i]} {imp[i] / imp.sum():.3f}' for i in o), flush=True)
    def lls(o): l = -(t * np.log(np.clip(o, 1e-6, 1)) + (1 - t) * np.log(np.clip(1 - o, 1e-6, 1))) * ok; return np.bincount(si, weights=l, minlength=len(us))
    c2 = np.bincount(si, weights=ok.astype(float), minlength=len(us)); A0 = lls(oofs['belief']); A = lls(oofs['belief+ctrl']); Bq = lls(oofs['belief+ctrl+level']); r2 = np.random.RandomState(2); dl = []; d0 = []
    for _ in range(500): i = r2.randint(0, len(us), len(us)); dl.append((Bq[i].sum() - A[i].sum()) / c2[i].sum()); d0.append((A[i].sum() - A0[i].sum()) / c2[i].sum())
    print(f'    logloss change: level over belief+ctrl {np.mean(dl):+.5f} +- {np.std(dl):.5f}   | ctrl over belief {np.mean(d0):+.5f} +- {np.std(d0):.5f}   (negative = better)', flush=True)
