import numpy as np
from sklearn.metrics import roc_auc_score
T = dict(np.load('sr_rows.npz')); u = 0.6568677
W = .5 * (np.abs(np.clip(T['y0'] * u, -2, 2)) + np.abs(np.clip(T['y1'] * u, -2, 2)))
dl = np.sign(T['y0'] - T['y1']); pm = T['p0'] - T['p1']; half = (T['seq'] % 2).astype(int)
def wp(y, p):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); ww = np.abs(y); s = ww.sum(); my = (ww*y).sum()/s; mp = (ww*p).sum()/s
    return (ww*(y-my)*(p-mp)).sum()/np.sqrt((ww*(y-my)**2).sum()*(ww*(p-mp)**2).sum())
# 4 random sequence folds for stability
rng = np.random.default_rng(0); S = np.unique(T['seq']); fold = dict(zip(S, rng.integers(0, 4, len(S)))); F = np.array([fold[s] for s in T['seq']])
for k in ('i1_w2000', 'i1_since', 'i1L_since', 'i1L_w200', 'i1L_w2000'):
    f = T[k]; lw = (T['age'] > 60).astype(float)
    for tag, g in (('all rows', f), ('long-wait only', f * lw)):
        d = []
        for h in range(4):
            A, Bm = F != h, F == h; out = []; base = []
            for yk, pk in (('y0', 'p0'), ('y1', 'p1')):
                y = np.clip(T[yk]*u, -2, 2); X = np.c_[T[pk], g, lw]; w = np.abs(y)
                beta = np.linalg.lstsq(X[A]*np.sqrt(w[A])[:, None], y[A]*np.sqrt(w[A]), rcond=None)[0]
                out.append(wp(y[Bm], X[Bm] @ beta)); base.append(wp(y[Bm], T[pk][Bm]))
            d.append(np.mean(out) - np.mean(base))
        print(f'{k} [{tag}] 4-fold metric diffs (large tick corr):', np.round(d, 4), 'mean %+.4f' % np.mean(d))
    s = dl != 0
    print('   residual AUC within model deciles per fold:', [round(np.mean([roc_auc_score(dl[b] > 0, f[b], sample_weight=W[b]) for b in [s & (F == h) & (pm >= q0) & (pm <= q1) for q0, q1 in zip(np.quantile(pm[s], np.linspace(0, 1, 11))[:-1], np.quantile(pm[s], np.linspace(0, 1, 11))[1:])]]), 3) for h in range(4)])
