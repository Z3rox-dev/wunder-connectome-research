import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
T = dict(np.load('sr_rows.npz')); u = 0.6568677
W = .5 * (np.abs(np.clip(T['y0'] * u, -2, 2)) + np.abs(np.clip(T['y1'] * u, -2, 2)))
dl = np.sign(T['y0'] - T['y1']); pm = T['p0'] - T['p1']
rng = np.random.default_rng(0); S = np.unique(T['seq']); fold = dict(zip(S, rng.integers(0, 4, len(S)))); F = np.array([fold[s] for s in T['seq']])
for nm, s in (('all', dl != 0), ('age>60', (dl != 0) & (T['age'] > 60)), ('tonext>100', (dl != 0) & (T['tonext'] > 100))):
    for feats in (['i1_w2000'], ['i1_since', 'i1_w200', 'i1_w2000'], ['i1_since', 'i1_w200', 'i1_w2000', 'osc300', 'rpos2000', 'lvl_dird', 'lvl_n']):
        Z = np.c_[pm, np.stack([np.sign(T[k]) * np.log1p(np.abs(T[k])) for k in feats], 1)][s]; Z = (Z - Z.mean(0)) / Z.std(0)
        yy = dl[s] > 0; ww = W[s]; ff = F[s]; d = []
        for h in range(4):
            a, b = ff != h, ff == h
            l0 = LogisticRegression(max_iter=300).fit(Z[a][:, :1], yy[a], sample_weight=ww[a]); l1 = LogisticRegression(max_iter=300).fit(Z[a], yy[a], sample_weight=ww[a])
            d.append(roc_auc_score(yy[b], l1.decision_function(Z[b]), sample_weight=ww[b]) - roc_auc_score(yy[b], l0.decision_function(Z[b][:, :1]), sample_weight=ww[b]))
        print(f'{nm:10s} +{",".join(feats)}: held-out AUC gain per fold {np.round(d, 4)} mean {np.mean(d):+.4f}')
