"""Q1: information upper bounds on small ticks. Descriptives per cell, then cross-fitted (V1<->V2) LightGBM residual on init c*p
with ORACLE features (non-causal): next-change direction, full next change, next two changes/path, future queues/book at t+k.  argv: regime"""
import sys, numpy as np, lightgbm as lgb, time
from sklearn.metrics import roc_auc_score
import tab
g = int(sys.argv[1]); t0 = time.time()
T = tab.table(g); E = tab.Ev(T, g); mt = T['meta']; print('built', {k: v.shape[1] for k, v in T.items()}, f'{time.time() - t0:.0f}s', flush=True)
Y, P, TON, H = E.Y, E.P, E.TON, E.H
w = 0.5 * (np.abs(np.clip(Y[:, 0], -2, 2)) + np.abs(np.clip(Y[:, 1], -2, 2)))
ndir = mt[:, 10]; yt0, yt1, sp = mt[:, 7], mt[:, 8], mt[:, 12]; ldir = np.sign(yt0 - yt1); pm = P[:, 0] - P[:, 1]
print(f'r{g} rows {len(Y)}  weight in cells:', ' '.join(f'{n} {w[(TON >= lo) & (TON < hi)].sum() / w.sum():.3f}' for (lo, hi), n in zip(tab.CELLS, tab.CN)),
      f' (tonext 0? {w[TON < 1].sum() / w.sum():.3f})')
for (lo, hi), n in zip(tab.CELLS, tab.CN):
    c = (TON >= lo) & (TON < hi); nz = c & (ndir != 0); W = w[c].sum()
    touch = (yt0 + yt1) == -sp
    print(f'  cell {n}: corr {wc if False else tab.wc2(Y, P, c):.3f}  label dir==next dir {w[c & (ldir == ndir)].sum() / W:.3f}  next dir 0 {w[c & (ndir == 0)].sum() / W:.3f}'
          f'  touch {w[c & touch].sum() / W:.3f}  |yt0| mean {np.average(np.abs(yt0[c]), weights=w[c]):.2f}  model AUC next dir {roc_auc_score(ndir[nz] > 0, pm[nz], sample_weight=w[nz]):.3f}'
          f'  label-dir AUC {roc_auc_score(ldir[c & (ldir != 0)] > 0, pm[c & (ldir != 0)], sample_weight=w[c & (ldir != 0)]):.3f}', flush=True)
la = np.log1p(mt[:, 13])
OR = [('p only', None), ('dir', ['o_dir']), ('next chg full', ['o_dx1']), ('next 2 + path', ['o_dx1', 'o_path']),
      ('queues +1', ['o_q1']), ('queues +2', ['o_q2']), ('queues +5', ['o_q5']), ('queues +10', ['o_q10']),
      ('book +2', ['o_qbook2']), ('book +5', ['o_qbook5']), ('book +10', ['o_qbook10'])]
prm = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.9, lambda_l2=1, verbose=-1, num_threads=4)
res = {}
for h in (1, 0):
    f, e = H != h, H == h; base = P[e]; E.report('ens8 raw', h, base)
    for nm, grp in OR:
        Z = np.zeros((len(Y), 0)) if grp is None else np.concatenate([T[k] for k in grp], 1)
        X = np.c_[P, la, Z]; pr = np.zeros((e.sum(), 2))
        for k in range(2):
            yk = np.clip(Y[f, k], -2, 2); ww = np.abs(yk); pf, pe = P[f, k], P[e, k]; c = (ww * yk * pf).sum() / (ww * pf * pf).sum()
            b = lgb.train(prm, lgb.Dataset(X[f], yk, weight=ww, init_score=c * pf), 300); pr[:, k] = c * pe + b.predict(X[e])
        res.setdefault(nm, []).append(E.report('oracle ' + nm, h, pr, base) - E.glob(h, base))
print(f'SUMMARY r{g} oracle global delta vs raw ens8 (h1, h0, mean):')
for nm, v in res.items(): print(f'   {nm:16s} {v[0]:+.5f} {v[1]:+.5f} {np.mean(v):+.5f}  (vs p-only {np.mean(v) - np.mean(res["p only"]):+.5f})')
print(f'done {time.time() - t0:.0f}s')
