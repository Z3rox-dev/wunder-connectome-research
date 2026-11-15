import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
T = dict(np.load('ts_rows.npz')); u = 0.6568677
W = .5 * (np.abs(np.clip(T['y0'] * u, -2, 2)) + np.abs(np.clip(T['y1'] * u, -2, 2)))
dl = np.sign(T['y0'] - T['y1']); pm = T['p0'] - T['p1']
rng = np.random.default_rng(0); S = np.unique(T['seq']); fold = dict(zip(S, rng.integers(0, 4, len(S)))); F = np.array([fold[s] for s in T['seq']])
FE = ['ts_since', 'ts_ema30', 'ts_ema300', 'ts_ema3000']
def wp(y, p):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); ww = np.abs(y); s = ww.sum(); my = (ww*y).sum()/s; mp = (ww*p).sum()/s
    return (ww*(y-my)*(p-mp)).sum()/np.sqrt((ww*(y-my)**2).sum()*(ww*(p-mp)**2).sum())
for nm, s in (('all', dl != 0), ('age>60', (dl != 0) & (T['age'] > 60))):
    print(nm, 'raw AUC', {k: round(roc_auc_score(dl[s] > 0, T[k][s], sample_weight=W[s]), 3) for k in FE}, 'corr with pm', {k: round(np.corrcoef(T[k][s], pm[s])[0, 1], 3) for k in FE})
    Z = np.c_[pm, np.stack([T[k] for k in FE], 1)][s]; Z = (Z - Z.mean(0)) / Z.std(0); yy = dl[s] > 0; ww = W[s]; ff = F[s]; d = []
    for h in range(4):
        a, b = ff != h, ff == h
        l0 = LogisticRegression(max_iter=300).fit(Z[a][:, :1], yy[a], sample_weight=ww[a]); l1 = LogisticRegression(max_iter=300).fit(Z[a], yy[a], sample_weight=ww[a])
        d.append(roc_auc_score(yy[b], l1.decision_function(Z[b]), sample_weight=ww[b]) - roc_auc_score(yy[b], l0.decision_function(Z[b][:, :1]), sample_weight=ww[b]))
    print('   held-out AUC gain per fold', np.round(d, 4), 'mean %+.4f' % np.mean(d))
X = np.stack([T[k] for k in FE], 1); X = (X - X.mean(0)) / X.std(0); d = []
for h in range(4):
    A, Bm = F != h, F == h; out = []; base = []
    for yk, pk in (('y0', 'p0'), ('y1', 'p1')):
        y = np.clip(T[yk]*u, -2, 2); Xa = np.c_[T[pk], X]; w = np.abs(y)
        beta = np.linalg.lstsq(Xa[A]*np.sqrt(w[A])[:, None], y[A]*np.sqrt(w[A]), rcond=None)[0]
        out.append(wp(y[Bm], Xa[Bm] @ beta)); base.append(wp(y[Bm], T[pk][Bm]))
    d.append(np.mean(out) - np.mean(base))
print('metric (large-tick corr) 4-fold diffs', np.round(d, 4), 'mean %+.4f' % np.mean(d))
