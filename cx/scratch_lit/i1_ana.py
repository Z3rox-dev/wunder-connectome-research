import numpy as np
from sklearn.metrics import roc_auc_score
T = dict(np.load('sr_rows.npz')); u = 0.6568677
W = .5 * (np.abs(np.clip(T['y0'] * u, -2, 2)) + np.abs(np.clip(T['y1'] * u, -2, 2)))
dl = np.sign(T['y0'] - T['y1']); pm = T['p0'] - T['p1']; half = (T['seq'] % 2).astype(int)
def wp(y, p):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); ww = np.abs(y); s = ww.sum(); my = (ww*y).sum()/s; mp = (ww*p).sum()/s
    return (ww*(y-my)*(p-mp)).sum()/np.sqrt((ww*(y-my)**2).sum()*(ww*(p-mp)**2).sum())
for k in ('i1_since', 'i1_w200', 'i1_w2000', 'osc300', 'rpos2000', 'lvl_dird'):
    f = T[k]; s = dl != 0
    print(k, 'corr with model pm %.3f' % np.corrcoef(f[s], pm[s])[0, 1], '| AUC by half', [round(roc_auc_score(dl[s & (half == h)] > 0, f[s & (half == h)], sample_weight=W[s & (half == h)]), 4) for h in (0, 1)])
    # residual AUC inside model-score deciles
    q = np.quantile(pm[s], np.linspace(0, 1, 11)); a = []
    for i in range(10):
        b = s & (pm >= q[i]) & (pm <= q[i+1]); a.append(roc_auc_score(dl[b] > 0, f[b], sample_weight=W[b]))
    print('    AUC within model deciles', np.round(a, 3))
    # metric-level single-feature correction fitted on one half
    for h in (0, 1):
        A, Bm = half == h, half != h; out = []; base = []
        for yk, pk in (('y0', 'p0'), ('y1', 'p1')):
            y = np.clip(T[yk]*u, -2, 2); X = np.c_[T[pk], f]; w = np.abs(y)
            beta = np.linalg.lstsq(X[A]*np.sqrt(w[A])[:, None], y[A]*np.sqrt(w[A]), rcond=None)[0]
            out.append(wp(y[Bm], X[Bm] @ beta)); base.append(wp(y[Bm], T[pk][Bm]))
        print(f'    metric fit h{h}: base {np.mean(base):.4f} -> {np.mean(out):.4f} ({np.mean(out)-np.mean(base):+.4f}) beta_f {beta[1]:+.4f}')
# per-sequence stability of the i1 signal
S = np.unique(T['seq']); cs = []
for sq in S:
    b = (T['seq'] == sq) & (dl != 0)
    if b.sum() > 300 and T['i1_w2000'][b].std() > 0: cs.append(np.corrcoef(T['i1_w2000'][b], dl[b])[0, 1])
cs = np.array(cs); print('per-seq corr(i1_w2000, dir): mean %.3f sd %.3f frac<0 %.2f n %d' % (cs.mean(), cs.std(), (cs < 0).mean(), len(cs)))
