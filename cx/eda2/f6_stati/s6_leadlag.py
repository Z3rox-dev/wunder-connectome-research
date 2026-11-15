"""Does the most recent i1 price change predict the direction of the next i0 quote change (large tick)? Logistic fit on train events,
AUC on valid events, overall and per causal window state; features gated by age of the i1 change."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
W = np.load('windows.npz')
def prep(E, ids, lab):
    pos = -np.ones(20000 if ids.max() < 20000 else ids.max() + 1, int); pos[ids] = np.arange(len(ids))
    i = E[:, 0].astype(int); r = E[:, 1].astype(int); j = np.minimum(r // 1000 - 2, lab.shape[1] - 1)
    st = lab[pos[i], j]
    d0 = E[:, 2]; lags = E[:, 3:6]; age = E[:, 6]; c50, c500 = E[:, 7], E[:, 8]; f = E[:, 9:31]; same = E[:, 31:53]
    g = [(age <= 1), (age > 1) & (age <= 10), (age > 10) & (age <= 100), (age > 100) & (age < 99999)]
    Fi1 = np.concatenate([f * gg[:, None] for gg in g], 1)
    base = np.c_[lags, np.log1p(np.minimum(age, 5000)), c50, c500]
    keep = d0 != 0
    return dict(st=st[keep], y=(d0[keep] > 0).astype(int), base=base[keep], i1=Fi1[keep], same=same[keep], age=age[keep])
T = prep(np.load('ev_train.npy'), W['bt'], W['labt']); V = prep(np.load('ev_valid.npy'), W['bv'], W['labv'])
print('eventi train', len(T['y']), 'valid', len(V['y']), 'quota su', V['y'].mean().round(3))
for nm, cols in (('solo lag di i0', ['base']), ('lag i0 + ultimo cambio i1', ['base', 'i1']), ('solo ultimo cambio i1', ['i1'])):
    Xt = np.concatenate([T[c] for c in cols], 1); Xv = np.concatenate([V[c] for c in cols], 1)
    m = LogisticRegression(C=1.0, max_iter=2000).fit(Xt, T['y']); pv = m.predict_proba(Xv)[:, 1]
    print(f'{nm:30s} AUC valid tutte {roc_auc_score(V["y"], pv):.4f}  ' + '  '.join(f'stato {s} {roc_auc_score(V["y"][V["st"] == s], pv[V["st"] == s]):.4f}' for s in range(3)))
    for a0, a1 in ((0, 1), (2, 10), (11, 100), (101, 99998)):
        k = (V['age'] >= a0) & (V['age'] <= a1)
        if k.sum() > 1000: print(f'      età cambio i1 {a0}-{a1} righe: n {k.sum()}  AUC {roc_auc_score(V["y"][k], pv[k]):.4f}')
