"""Q2: model-limitedness on small ticks. Cross-fitted (V1<->V2) causal correctors.
(A) next-change direction classifier: weighted AUC per cell, model-only [pm, P, log age] vs + causal groups.
(B) LightGBM residual on init c*p with causal groups (regularised 'reg' and stronger 'big' settings), per cell + global delta.
argv: regime  mode(A|B|AB)  [groups comma list]"""
import sys, numpy as np, lightgbm as lgb, time
from sklearn.metrics import roc_auc_score
import tab
g = int(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else 'AB'; t0 = time.time()
T = tab.table(g); E = tab.Ev(T, g); mt = T['meta']; print('built', f'{time.time() - t0:.0f}s', flush=True)
Y, P, TON, H = E.Y, E.P, E.TON, E.H
w = 0.5 * (np.abs(np.clip(Y[:, 0], -2, 2)) + np.abs(np.clip(Y[:, 1], -2, 2)))
d = mt[:, 10]; pm = P[:, 0] - P[:, 1]; la = np.log1p(mt[:, 13])
CG = ['c_book', 'c_q', 'c_tr', 'c_last', 'c_i1', 'c_tm']
GR = {'none': np.zeros((len(Y), 0))}
for k in CG: GR[k] = T[k]
GR['all'] = np.concatenate([T[k] for k in CG], 1)
sel = sys.argv[3].split(',') if len(sys.argv) > 3 else list(GR)
del T
if 'A' in mode:
    pc = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_data_in_leaf=1000, lambda_l2=10, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, verbose=-1, num_threads=4)
    nz = d != 0
    for h in (1, 0):
        f, e = nz & (H != h), nz & (H == h); t = TON[e]
        s = f'A r{g} h{h} pm alone      '
        for (lo, hi), n in zip(tab.CELLS, tab.CN): c = (t >= lo) & (t < hi); s += f' {n} {roc_auc_score(d[e][c] > 0, pm[e][c], sample_weight=w[e][c]):.4f}'
        print(s, flush=True)
        for nm in sel:
            X = np.c_[pm, P, la, GR[nm]]; b = lgb.train(pc, lgb.Dataset(X[f], (d[f] > 0).astype(float), weight=w[f]), 400); pr = b.predict(X[e])
            s = f'A r{g} h{h} {nm:12s}'
            for (lo, hi), n in zip(tab.CELLS, tab.CN): c = (t >= lo) & (t < hi); s += f' {n} {roc_auc_score(d[e][c] > 0, pr[c], sample_weight=w[e][c]):.4f}'
            print(s, f'{time.time() - t0:.0f}s', flush=True)
if 'B' in mode:
    PRM = {'reg': (dict(objective='regression', learning_rate=0.03, num_leaves=15, min_data_in_leaf=5000, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=4), 150),
           'big': (dict(objective='regression', learning_rate=0.03, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=4), 500)}
    res = {}
    for h in (1, 0):
        f, e = H != h, H == h; base = P[e]; E.report('B ens8 raw', h, base)
        for pn, (prm, nr) in PRM.items():
            for nm in sel:
                X = np.c_[P, la, GR[nm]]; pr = np.zeros((e.sum(), 2))
                for k in range(2):
                    yk = np.clip(Y[f, k], -2, 2); ww = np.abs(yk); pf, pe = P[f, k], P[e, k]; c = (ww * yk * pf).sum() / (ww * pf * pf).sum()
                    b = lgb.train(prm, lgb.Dataset(X[f], yk, weight=ww, init_score=c * pf), nr); pr[:, k] = c * pe + b.predict(X[e])
                res.setdefault((pn, nm), []).append(E.report(f'B {pn} {nm}', h, pr, base) - E.glob(h, base))
    print(f'SUMMARY r{g} corrector global delta vs raw ens8 (h1, h0, mean, vs none):')
    for (pn, nm), v in res.items(): print(f'   {pn} {nm:10s} {v[0]:+.5f} {v[1]:+.5f} {np.mean(v):+.5f}  vs none {np.mean(v) - np.mean(res[(pn, "none")]):+.5f}')
print(f'done {time.time() - t0:.0f}s')
