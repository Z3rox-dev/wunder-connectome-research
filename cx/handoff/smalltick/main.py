"""Small-tick study, one regime per process (container CPU quota ~6 cores shared -> few threads).
Cross-fitted V1<->V2 LightGBM residual on init c*p (y clipped, weight |y|), per cell (rows to next a6 i0 quote change) + global pooled delta.
Phases: B = causal correctors (Q2), A = next-change direction classifier AUC (Q2), O = oracles (Q1).  argv: regime threads phases"""
import sys, numpy as np, lightgbm as lgb, time
from sklearn.metrics import roc_auc_score
import tab
g = int(sys.argv[1]); NT = int(sys.argv[2]); PH = sys.argv[3]; t0 = time.time()
T = tab.table(g, 8); E = tab.Ev(T, g); mt = T['meta']; print('built', f'{time.time() - t0:.0f}s', flush=True)
Y, P, TON, H = E.Y, E.P, E.TON, E.H
w = 0.5 * (np.abs(np.clip(Y[:, 0], -2, 2)) + np.abs(np.clip(Y[:, 1], -2, 2)))
d = mt[:, 10]; pm = P[:, 0] - P[:, 1]; la = np.log1p(mt[:, 13])
CG = ['c_book', 'c_q', 'c_tr', 'c_last', 'c_i1', 'c_tm']
ALL = np.concatenate([T[k] for k in CG], 1)
REG = dict(objective='regression', learning_rate=0.03, num_leaves=15, min_data_in_leaf=5000, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, max_bin=63, verbose=-1, num_threads=NT)
BIG = dict(objective='regression', learning_rate=0.05, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, max_bin=63, verbose=-1, num_threads=NT)
ORP = dict(objective='regression', learning_rate=0.1, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.9, lambda_l2=1, max_bin=63, verbose=-1, num_threads=NT)
CLF = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_data_in_leaf=1000, lambda_l2=10, feature_fraction=.5, bagging_fraction=.8, bagging_freq=1, max_bin=63, verbose=-1, num_threads=NT)
res = {}
def corr(tag, Z, prm, nr):
    out = []
    for h in (1, 0):
        f, e = H != h, H == h; base = P[e]; X = np.c_[P, la, Z]; pr = np.zeros((e.sum(), 2))
        for k in range(2):
            yk = np.clip(Y[f, k], -2, 2); ww = np.abs(yk); pf, pe = P[f, k], P[e, k]; c = (ww * yk * pf).sum() / (ww * pf * pf).sum()
            b = lgb.train(prm, lgb.Dataset(X[f], yk, weight=ww, init_score=c * pf), nr); pr[:, k] = c * pe + b.predict(X[e])
        out.append(E.report(tag, h, pr, base) - E.glob(h, base))
    res[tag] = out; print(f'   -> {tag}: global d h1 {out[0]:+.5f} h0 {out[1]:+.5f} mean {np.mean(out):+.5f}  [{time.time() - t0:.0f}s]', flush=True)
for h in (1, 0): E.report('ens8 raw', h, P[H == h])
if 'B' in PH:
    corr('B reg none', np.zeros((len(Y), 0)), REG, 150)
    corr('B reg all', ALL, REG, 150)
if 'A' in PH:
    nz = d != 0
    for h in (1, 0):
        f, e = nz & (H != h), nz & (H == h); t = TON[e]
        s = f'A r{g} h{h} pm alone'
        for (lo, hi), n in zip(tab.CELLS, tab.CN): c = (t >= lo) & (t < hi); s += f' {n} {roc_auc_score(d[e][c] > 0, pm[e][c], sample_weight=w[e][c]):.4f}'
        print(s, flush=True)
        for nm, Z in (('model-only', np.zeros((len(Y), 0))), ('model+all', ALL)):
            X = np.c_[pm, P, la, Z]; b = lgb.train(CLF, lgb.Dataset(X[f], (d[f] > 0).astype(float), weight=w[f]), 300); pr = b.predict(X[e])
            s = f'A r{g} h{h} {nm}'
            for (lo, hi), n in zip(tab.CELLS, tab.CN): c = (t >= lo) & (t < hi); s += f' {n} {roc_auc_score(d[e][c] > 0, pr[c], sample_weight=w[e][c]):.4f}'
            print(s, f'[{time.time() - t0:.0f}s]', flush=True)
if 'O' in PH:
    for nm, grp in (('O p only', []), ('O dir', ['o_dir']), ('O next chg full', ['o_dx1']), ('O next 2 + path 64 ev', ['o_dx1', 'o_path', 'o_path2']),
                    ('O queues +1', ['o_q1']), ('O queues +5', ['o_q5']), ('O queues +10', ['o_q10']), ('O book +5', ['o_qbook5'])):
        corr(nm, np.concatenate([T[k] for k in grp], 1) if grp else np.zeros((len(Y), 0)), ORP, 150)
if 'G' in PH:
    for k in CG: corr(f'B reg {k}', T[k], REG, 150)
if 'X' in PH:
    corr('B big all', ALL, BIG, 300)
print(f'SUMMARY r{g}:'); [print(f'   {k:26s} {v[0]:+.5f} {v[1]:+.5f} mean {np.mean(v):+.5f}') for k, v in res.items()]
print(f'done {time.time() - t0:.0f}s')
