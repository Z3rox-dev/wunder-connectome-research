import numpy as np, sys
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
T = dict(np.load('sr_rows.npz')); u = 0.6568677
W = .5 * (np.abs(np.clip(T['y0'] * u, -2, 2)) + np.abs(np.clip(T['y1'] * u, -2, 2)))
dl = np.sign(T['y0'] - T['y1']); pm = T['p0'] - T['p1']
half = (T['seq'] % 2).astype(int)
FE = [k for k in T if k not in ('seq', 'y0', 'y1', 'p0', 'p1', 'age', 'tonext', 'sp')]
def wp(y, p, w=None):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); ww = np.abs(y); s = ww.sum(); my = (ww*y).sum()/s; mp = (ww*p).sum()/s
    return (ww*(y-my)*(p-mp)).sum()/np.sqrt((ww*(y-my)**2).sum()*(ww*(p-mp)**2).sum())
slices = {'all': np.ones(len(W), bool), 'age>60': T['age'] > 60, 'age>200': T['age'] > 200, 'tonext>100(diag)': T['tonext'] > 100}
for nm, s in slices.items():
    s = s & (dl != 0)
    print(f'== slice {nm}: rows {s.sum()}, weight share {W[s].sum()/W[dl!=0].sum():.3f}, model AUC {roc_auc_score(dl[s]>0, pm[s], sample_weight=W[s]):.4f}')
    line = []
    for k in FE:
        f = T[k][s]
        if f.std() == 0: continue
        line.append(f'{k} {roc_auc_score(dl[s]>0, f, sample_weight=W[s]):.3f}')
    print('   raw AUC: ' + ' | '.join(line))
    # residual: logistic on [pm, feats] fit on half 0 -> AUC on half 1 and vice versa
    Z = np.c_[pm, np.stack([T[k] for k in FE], 1)][s]; Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9); yy = dl[s] > 0; ww = W[s]; hh = half[s]
    res = []
    for h in (0, 1):
        a, b = hh == h, hh != h
        for cols, tag in (([0], 'pm'), (list(range(Z.shape[1])), 'pm+all')):
            lr = LogisticRegression(max_iter=300, C=1.0).fit(Z[a][:, cols], yy[a], sample_weight=ww[a])
            res.append((h, tag, roc_auc_score(yy[b], lr.decision_function(Z[b][:, cols]), sample_weight=ww[b])))
    print('   held-out AUC: ' + ' '.join(f'h{h}->{1-h} {t} {v:.4f}' for h, t, v in res))
# metric-level linear correction on all large-tick scored rows (fit half -> eval other half)
X = np.stack([T[k] for k in FE], 1); X = (X - X.mean(0)) / (X.std(0) + 1e-9)
for h in (0, 1):
    a, b = half == h, half != h
    base = .5 * (wp(T['y0'][b]*u, T['p0'][b]) + wp(T['y1'][b]*u, T['p1'][b]))
    out = []
    for j, (yk, pk) in enumerate((('y0', 'p0'), ('y1', 'p1'))):
        y = np.clip(T[yk]*u, -2, 2); A = np.c_[T[pk], X]; w = np.abs(y)
        beta = np.linalg.lstsq(A[a] * np.sqrt(w[a])[:, None], y[a] * np.sqrt(w[a]), rcond=None)[0]
        out.append(wp(y[b], A[b] @ beta))
    print(f'metric large tick: fit h{h} -> eval: base {base:.4f}  corrected {np.mean(out):.4f}  (diff {np.mean(out)-base:+.4f})')
