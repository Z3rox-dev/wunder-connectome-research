"""Denoised (Rao-Blackwellised) test of 'information present now': in the fit half, build out-of-fold ORACLE predictions
o = E[y | p, future path] (2 folds by sequence), then fit a causal corrector (init c*p, all causal groups) to the target o instead of the noisy y.
If current-state features predict the future path beyond the model, this lower-variance target exposes it. Evaluate on the other half vs true y.
argv: regime threads"""
import sys, numpy as np, lightgbm as lgb, time
import tab
g = int(sys.argv[1]); NT = int(sys.argv[2]); t0 = time.time()
T = tab.table(g, 8); E = tab.Ev(T, g); mt = T['meta']; print('built', f'{time.time() - t0:.0f}s', flush=True)
Y, P, H, seq = E.Y, E.P, E.H, E.seq; la = np.log1p(mt[:, 13])
ALL = np.concatenate([T[k] for k in ['c_book', 'c_q', 'c_tr', 'c_last', 'c_i1', 'c_tm']], 1)
ORC = np.concatenate([T[k] for k in ['o_dx1', 'o_path', 'o_path2']], 1); del T
ORP = dict(objective='regression', learning_rate=0.1, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.9, lambda_l2=1, max_bin=63, verbose=-1, num_threads=NT)
REG = dict(objective='regression', learning_rate=0.03, num_leaves=15, min_data_in_leaf=5000, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, max_bin=63, verbose=-1, num_threads=NT)
BIG = dict(objective='regression', learning_rate=0.05, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, max_bin=63, verbose=-1, num_threads=NT)
XO = np.c_[P, la, ORC]; XC = np.c_[P, la, ALL]; res = {}
for h in (1, 0):
    f, e = np.flatnonzero(H != h), H == h; base = P[e]; fold = seq[f] % 2
    O = np.zeros((len(f), 2))
    for k in range(2):
        for a in (0, 1):
            tr, te = f[fold == a], f[fold != a]
            yk = np.clip(Y[tr, k], -2, 2); ww = np.abs(yk); c = (ww * yk * P[tr, k]).sum() / (ww * P[tr, k] ** 2).sum()
            b = lgb.train(ORP, lgb.Dataset(XO[tr], yk, weight=ww, init_score=c * P[tr, k]), 150); O[fold != a, k] = c * P[te, k] + b.predict(XO[te])
    print(f'h{h} oof oracle corr on fit half {tab.wc2(Y[f], O):.4f} (model {tab.wc2(Y[f], P[f]):.4f})  [{time.time() - t0:.0f}s]', flush=True)
    for pn, (prm, nr) in (('reg', (REG, 150)), ('big', (BIG, 300))):
        for nm, X in (('none', np.c_[P, la]), ('all', XC)):
            pr = np.zeros((e.sum(), 2))
            for k in range(2):
                yk = np.clip(Y[f, k], -2, 2); ww = np.abs(yk); tk = np.clip(O[:, k], -2, 2); c = (ww * tk * P[f, k]).sum() / (ww * P[f, k] ** 2).sum()
                b = lgb.train(prm, lgb.Dataset(X[f], tk, weight=ww, init_score=c * P[f, k]), nr); pr[:, k] = c * P[e, k] + b.predict(X[e])
            res.setdefault(f'{pn} {nm}', []).append(E.report(f'RB {pn} {nm}', h, pr, base) - E.glob(h, base))
print(f'SUMMARY RB r{g}:'); [print(f'   {k:10s} {v[0]:+.5f} {v[1]:+.5f} mean {np.mean(v):+.5f}') for k, v in res.items()]
print(f'done {time.time() - t0:.0f}s')
