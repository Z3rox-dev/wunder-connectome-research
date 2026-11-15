"""Efficiency of the prediction in time: weighted regression y_t ~ p_t + p_{t-d} per regime (and at event rows). A non-zero coefficient on the past
prediction = the model under/over-reacts (sluggish or jumpy). Fit V1 -> test V2 (and reverse), causal (past predictions only)."""
import numpy as np; from lib import *
t = load(); reg = t['reg'].astype(int); seq = t['seq'].astype(int); L = list(t['lags']); LP = t['lagp'].astype(np.float32)
v1 = np.sort(np.random.RandomState(0).permutation(1873)[:936]); isv1 = np.isin(seq, v1)
base = score(t)
for d in (1, 5, 20):
    j = L.index(-d); out = []
    for sub, nm in ((np.ones(len(seq), bool), 'tutte'), (t['age'] == 0, 'righe evento')):
        Pn = np.c_[t['p0'], t['p1']].copy(); coefs = []
        for g in range(4):
            for tr, te in ((isv1, ~isv1), (~isv1, isv1)):
                for k in range(2):
                    a = (reg == g) & tr & sub; b = (reg == g) & te & sub
                    y = np.clip(t[f'y{k}'][a], -2, 2); w = np.abs(y); X = np.c_[np.ones(a.sum()), t[f'p{k}'][a], LP[a, j, k]]
                    c = np.linalg.solve((X * w[:, None]).T @ X, (X * w[:, None]).T @ y)
                    Pn[b, k] = c[0] + c[1] * t[f'p{k}'][b] + c[2] * LP[b, j, k]
                    if tr is isv1: coefs.append((g, k, c[1], c[2]))
        tt = dict(t); tt['p0'], tt['p1'] = Pn[:, 0], Pn[:, 1]
        out.append(f'{nm}: {score(tt) - base:+.5f}')
        cs = ' '.join(f'r{g}t{k}:{c2/(c1+c2):+.2f}' for g, k, c1, c2 in coefs)
        print(f'd={d:2d} {nm:12s} guadagno fuori campione {score(tt) - base:+.5f} | peso relativo della previsione passata {cs}')
