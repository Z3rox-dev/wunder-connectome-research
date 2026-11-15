"""How much of the model's correlation does each interpretable signal explain? Per regime, cross-fitted by sequence half (V1<->V2).
Binned table per feature, then LightGBM on all interpretable features together; also R^2 of the model prediction explained."""
import numpy as np, lightgbm as lgb, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common_f4 import *
c = add_derived(load_valid()); u = c['unit']; reg = c['reg'].astype(int); half = c['half']; cell = np.load('cellid.npy')
c['lage'] = np.log1p(c['age']); c['dep'] = c['bbdep'] - c['badep']
FE = ['imb', 'bb', 'ba', 'spread', 'lage', 'lastdir', 'lastsp', 'mom10', 'bbdep', 'badep', 'ntr', 'ev200', 'i1act']
Y = [c['y0'] * u, c['y1'] * u]; P = [c['p0'], c['p1']]
def table_pred(f, y, w, tr, te, nb=20):
    vals = np.unique(f[tr])
    if len(vals) <= 25: edges = (vals[1:] + vals[:-1]) / 2
    else: edges = np.unique(np.quantile(f[tr], np.linspace(0, 1, nb + 1)[1:-1]))
    b = np.digitize(f, edges); K = len(edges) + 1
    num = np.bincount(b[tr], y[tr] * w[tr], K); den = np.bincount(b[tr], w[tr], K)
    m = num / np.maximum(den, 1e-9); m[den == 0] = (y[tr] * w[tr]).sum() / w[tr].sum()
    return m[b[te]]
res = {}
lines = ['| segnale | ' + ' | '.join(f'{UNITS[g]}' for g in range(4)) + ' |', '|---|' + '---|' * 4]
for g in range(4):
    s = reg == g; res[g] = {}
    res[g]['MODELLO'] = wp(c, P[0], P[1], s)
for nm in FE + ['TUTTI (GBM)', 'TUTTI+p (GBM)']:
    row = []
    for g in range(4):
        s = reg == g; idx = np.flatnonzero(s)
        pr = [np.zeros(len(idx)), np.zeros(len(idx))]; r2 = []
        for t in range(2):
            y = np.clip(Y[t][idx], -2, 2); w = np.ones(len(idx))   # mean-of-y table (unweighted mean: E[y|bin])
            for h in range(2):
                tr = half[idx] != h; te = half[idx] == h
                if nm.startswith('TUTTI'):
                    cols = FE + (['p0', 'p1'] if '+p' in nm else [])
                    X = np.stack([c[f][idx] for f in cols], 1)
                    m = lgb.LGBMRegressor(n_estimators=300, num_leaves=63, learning_rate=.05, min_child_samples=500, subsample=.5, subsample_freq=1, verbose=-1)
                    m.fit(X[tr][::3], y[tr][::3], sample_weight=np.abs(y[tr][::3]) + .05)
                    pr[t][te] = m.predict(X[te])
                else:
                    pr[t][te] = table_pred(c[nm][idx], y, w, tr, te)
        full0 = np.zeros(len(c['y0']), np.float32); full1 = full0.copy(); full0[idx] = pr[0]; full1[idx] = pr[1]
        sc = wp(c, full0, full1, s)
        rp = .5 * (np.corrcoef(pr[0], P[0][idx])[0, 1] ** 2 + np.corrcoef(pr[1], P[1][idx])[0, 1] ** 2)
        res[g][nm] = (sc, rp); row.append(f'{sc:.3f} (R² con p {rp:.2f})')
    lines.append(f'| {nm} | ' + ' | '.join(row) + ' |'); print(lines[-1], flush=True)
lines.append('| MODELLO (8 LE8T) | ' + ' | '.join(f'{res[g]["MODELLO"]:.3f}' for g in range(4)) + ' |')
open('signals.md', 'w').write('\n'.join(lines) + '\n'); print(lines[-1])
