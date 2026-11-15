"""Direction of the NEXT quote move per stay (all stays, not only scored rows): do the level-memory features add to the model's own belief (p0, p1 at the first row of the stay)?
usage: python lvl5.py REG BASEFILE   (V2 stays only, base honest there; 4-fold by sequence; GBM binary, logloss / AUC with sequence bootstrap)"""
import numpy as np, lightgbm as lgb, sys, os, time
from sklearn.metrics import roc_auc_score
REG = int(sys.argv[1]); BASE = sys.argv[2]
d = np.load(f'/dev/shm/lvl/r{REG}_stays.npz'); seq = d['seq']; row = d['row']; F = d['F']; dnx = d['dnx']; SV = d['SV']; FN = list(d['names'])
r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); V2 = np.sort(vp[936:])
use = np.isin(seq, V2) & (dnx != 0) & (row >= 99); seq = seq[use]; row = row[use]; F = F[use]; dnx = dnx[use]; SV = SV[use]
P = np.load(BASE, mmap_mode='r'); p = np.zeros((len(seq), 2), np.float32); p2 = np.zeros((len(seq), 2), np.float32)
for s in np.unique(seq):
    i = seq == s; a = np.asarray(P[s]).astype(np.float32); p[i] = a[row[i]]; p2[i] = a[np.minimum(row[i] + 3, 19999)]
t = (dnx > 0).astype(np.float64); us = np.unique(seq); print(f'r{REG}: stays {len(seq)} in {len(us)} seq; P(up) {t.mean():.4f}; stay duration median {np.exp(np.median(SV[:, 4])):.0f} rows', flush=True)
CTRLN = ['mv1', 'mv2', 'mv3', 'mv4', 'zig', 'net8', 'net32']; ci = [FN.index(n) for n in CTRLN]; li = [j for j, n in enumerate(FN) if n not in CTRLN and n not in ('nstay', 'mlogdur')]
B = np.concatenate([p, p[:, :1] - p[:, 1:], SV[:, :4]], 1); nb = ['p0', 'p1', 'pd', 'lvb', 'lva', 'imb', 'spread']
sets = {'belief': (B, nb), 'belief+ctrl': (np.concatenate([B, F[:, ci]], 1), nb + CTRLN), 'belief+ctrl+level': (np.concatenate([B, F[:, ci], F[:, li]], 1), nb + CTRLN + [FN[j] for j in li])}
rs = np.random.RandomState(1); fold = rs.permutation(len(us)) % 4; fmap = dict(zip(us, fold)); fo = np.array([fmap[s] for s in seq])
par = dict(objective='binary', learning_rate=.05, num_leaves=31, min_data_in_leaf=2000, feature_fraction=.8, bagging_fraction=.7, bagging_freq=1, lambda_l2=20.0, num_threads=24, verbose=-1)
oofs = {}
for tag, (X, nm) in sets.items():
    oof = np.zeros(len(t)); imp = np.zeros(len(nm)); t0 = time.time()
    for f in range(4):
        tr = fo != f; te = ~tr; b = lgb.train(par, lgb.Dataset(X[tr].astype(np.float32), label=t[tr], feature_name=nm), num_boost_round=300); oof[te] = b.predict(X[te].astype(np.float32)); imp += b.feature_importance('gain')
    oofs[tag] = oof; ll = -np.mean(t * np.log(np.clip(oof, 1e-6, 1)) + (1 - t) * np.log(np.clip(1 - oof, 1e-6, 1)))
    o = np.argsort(-imp)[:12]; print(f'{tag:18s} ({len(nm)} feat, {time.time() - t0:.0f}s): logloss {ll:.5f}  AUC {roc_auc_score(t, oof):.5f}   top gain: ' + ', '.join(f'{nm[i]} {imp[i] / imp.sum():.3f}' for i in o), flush=True)
def ll_seq(o):      # per-sequence sums for the bootstrap
    l = -(t * np.log(np.clip(o, 1e-6, 1)) + (1 - t) * np.log(np.clip(1 - o, 1e-6, 1))); return np.bincount(np.searchsorted(us, seq), weights=l, minlength=len(us))
cnt = np.bincount(np.searchsorted(us, seq), minlength=len(us)); A = ll_seq(oofs['belief+ctrl']); Bq = ll_seq(oofs['belief+ctrl+level']); A0 = ll_seq(oofs['belief']); r2 = np.random.RandomState(2); dl = []; d0 = []
for _ in range(500): i = r2.randint(0, len(us), len(us)); dl.append((Bq[i].sum() - A[i].sum()) / cnt[i].sum()); d0.append((A[i].sum() - A0[i].sum()) / cnt[i].sum())
print(f'logloss change from the level features (over belief+ctrl): {np.mean(dl):+.5f} +- {np.std(dl):.5f}   | from ctrl over belief: {np.mean(d0):+.5f} +- {np.std(d0):.5f}')
dur = np.exp(SV[:, 4]); 
for a, b_ in ((1, 5), (5, 20), (20, 100), (100, 500), (500, 10 ** 9)):
    i = (dur >= a) & (dur < b_)
    if i.sum() > 5000: print(f'   stays lasting {a}-{b_} rows: share {i.mean():.3f}  AUC belief {roc_auc_score(t[i], oofs["belief"][i]):.4f}  +ctrl {roc_auc_score(t[i], oofs["belief+ctrl"][i]):.4f}  +level {roc_auc_score(t[i], oofs["belief+ctrl+level"][i]):.4f}')
