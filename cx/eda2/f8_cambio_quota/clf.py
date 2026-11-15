"""Dedicated next-quote-change direction classifier vs model, per regime, V1<->V2 cross-fit. Reports AUC overall and by tonext bucket and age bucket."""
import numpy as np, sys, lightgbm as lgb
sys.path.insert(0, '.'); from build import RN
from sklearn.metrics import roc_auc_score
R = np.load('rows.npy', mmap_mode='r'); c = {n: np.asarray(R[:, k]) for k, n in enumerate(RN)}
UN = np.array([.125, .241, .469, .657]); u = UN[c['reg'].astype(int)]
W = .5 * (np.abs(np.clip(c['y0'] * u, -2, 2)) + np.abs(np.clip(c['y1'] * u, -2, 2)))
dn = np.sign(c['nb'] + c['na']); pm = c['p0'] - c['p1']; ps = c['p0'] + c['p1']
F = ['sp', 'age', 'lb', 'la', 'qb', 'qa', 'qb_ev', 'qa_ev', 'dqb16', 'dqa16', 'dqb64', 'dqa64', 'sqb', 'sqa', 'ntr', 'tr16', 'mom10', 'i1act', 'a0', 'a2', 'a3', 'a4', 'a5', 'a7', 'ev200']
X = np.stack([c[f] for f in F] + [c['qb'] - c['qa'], (c['qb'] - c['qb_ev']) - (c['qa'] - c['qa_ev'])], 1)
names = F + ['qdiff', 'depdiff']
out = {}
for g in [int(a) for a in sys.argv[1:]] or [3, 2, 1, 0]:
    s = (c['reg'] == g) & (dn != 0)
    for mode in ('feat', 'feat+model'):
        Xg = np.c_[X[s], pm[s], ps[s]] if mode == 'feat+model' else X[s]
        yg = dn[s] > 0; wg = W[s]; h = c['half'][s]; pr = np.zeros(s.sum())
        for f in (0, 1):
            tr, te = h == f, h != f
            m = lgb.LGBMClassifier(n_estimators=400, learning_rate=.05, num_leaves=63, min_child_samples=500, subsample=.5, subsample_freq=1, colsample_bytree=.8, verbose=-1, n_jobs=16)
            m.fit(Xg[tr], yg[tr], sample_weight=wg[tr]); pr[te] = m.predict_proba(Xg[te])[:, 1]
        if mode == 'feat+model': np.save(f'clfprob_g{g}.npy', pr)
        tn = c['tonext'][s]; ag = c['age'][s]
        line = f'reg {g} {mode:10s} AUC clf {roc_auc_score(yg, pr, sample_weight=wg):.4f} model {roc_auc_score(yg, pm[s], sample_weight=wg):.4f} |'
        for lo, hi in ((0, 20), (20, 100), (100, 99999)):
            b = (tn >= lo) & (tn < hi); line += f' next{lo}-{hi} {roc_auc_score(yg[b], pr[b], sample_weight=wg[b]):.3f}/{roc_auc_score(yg[b], pm[s][b], sample_weight=wg[b]):.3f}'
        for lo, hi in ((0, 20), (20, 200), (200, 99999)):
            b = (ag >= lo) & (ag < hi); line += f' age{lo}-{hi} {roc_auc_score(yg[b], pr[b], sample_weight=wg[b]):.3f}/{roc_auc_score(yg[b], pm[s][b], sample_weight=wg[b]):.3f}'
        print(line, flush=True)
        if mode == 'feat':
            imp = sorted(zip(m.booster_.feature_importance('gain'), names), reverse=True)[:8]; print('   top gain:', [n for _, n in imp])
