"""Step 2: causal precursors of the decisive next i0 quote change during r3 long waits.
(A) direction classifier: sign of the next mid move, [model pm, age] vs [+group]; cross-fitted V1<->V2; weighted AUC in waits cells.
(B) residual corrector on y (init_score c*p, regularised LightGBM as scr.py) restricted to r3; r3 cells + global delta."""
import sys, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from ev import *
w = 0.5 * (np.abs(np.clip(Y[:, 0], -2, 2)) + np.abs(np.clip(Y[:, 1], -2, 2)))
d = np.sign(col('nb') + col('na')); pm = P[:, 0] - P[:, 1]; la = np.log1p(col('age'))
def g(*n): return np.stack([col(c) for c in n], 1)
q = g('qb', 'qa', 'qimb', 'dqb_s', 'dqa_s', 'velb', 'vela', 'accb', 'acca', 'dqb16', 'dqa16', 'dqb64', 'dqa64', 'qb_ev', 'qa_ev')
fl = g('addb', 'adda', 'canb', 'cana', 'trb', 'tra', 'ntr_s', 'ntr64'); fl = np.c_[fl, fl[:, 0] - fl[:, 1], fl[:, 2] - fl[:, 3], fl[:, 4] - fl[:, 5],
                                                                           (fl[:, 2] + fl[:, 4]) / (col('age') + 1), (fl[:, 3] + fl[:, 5]) / (col('age') + 1)]
tr = g(*[f'dps{i}' for i in range(4)], *[f'dvs{i}' for i in range(4)], *[f'dp64_{i}' for i in range(4)])
i1 = g('i1n_s', 'i1m_s', 'i1m500', 'i1imb', 'di1imb_s')
last = g('lb', 'la', 'prevwait', 'ltr', 'mom3', 'mom10', 'mom30', 'nev1000')
tm = g('a0', 'a2', 'a3', 'a4', 'a5', 'a6', 'a7', 'sp')
GR = {'none': np.zeros((len(R), 0)), 'queues': q, 'flow-decomp': fl, 'trades dp/dv': tr, 'i1 in wait': i1, 'last-change cfg': last, 'timers': tm}
GR['all'] = np.concatenate([GR[k] for k in ('queues', 'flow-decomp', 'trades dp/dv', 'i1 in wait', 'last-change cfg', 'timers')], 1)
mode = sys.argv[1] if len(sys.argv) > 1 else 'AB'
if 'A' in mode:
    pc = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=2000, lambda_l2=10, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, verbose=-1, num_threads=4)
    nz = d != 0
    for h in (1, 0):
        f, e = nz & (HALFV != h), nz & (HALFV == h); t = TON[e]
        s = f'A h{h} model pm alone: '
        for (lo, hi), n in zip(CELLS, CN): c = (t >= lo) & (t < hi); s += f' {n} {roc_auc_score(d[e][c] > 0, pm[e][c], sample_weight=w[e][c]):.4f}'
        print(s, flush=True)
        # train the classifier only on waits (age>=20 is causal; we fit on all rows but weight by |y|)
        for nm, Z in GR.items():
            X = np.c_[pm, P, la, Z]; bst = lgb.train(pc, lgb.Dataset(X[f], (d[f] > 0).astype(float), weight=w[f]), 300); pr = bst.predict(X[e])
            s = f'A h{h} {nm:16s}'
            for (lo, hi), n in zip(CELLS, CN): c = (t >= lo) & (t < hi); s += f' {n} {roc_auc_score(d[e][c] > 0, pr[c], sample_weight=w[e][c]):.4f}'
            print(s, flush=True)
if 'B' in mode:
    prm = dict(objective='regression', learning_rate=0.03, num_leaves=15, min_data_in_leaf=5000, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=4)
    for h in (1, 0):
        f, e = HALFV != h, HALFV == h; base = P[e]; report('B ens8 raw', h, base)
        for nm, Z in GR.items():
            X = np.c_[P, la, Z]; pr = np.zeros((e.sum(), 2))
            for k in range(2):
                yk = np.clip(Y[f, k], -2, 2); ww = np.abs(yk); pf, pe = P[f, k], P[e, k]; c = (ww * yk * pf).sum() / (ww * pf * pf).sum()
                bst = lgb.train(prm, lgb.Dataset(X[f], yk, weight=ww, init_score=c * pf), 150); pr[:, k] = c * pe + bst.predict(X[e])
            report('B ' + nm, h, pr, base)
