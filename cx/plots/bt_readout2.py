"""Step 3b: residual readout. The plain GBM readout (bt_readout.py) loses to the raw model even with M only, so here the GBM starts from the raw
model prediction (init_score = p_t) and only learns corrections (strongly regularised, early-stopped on 20% of V1 sequences).
Sets: M (p-derived only: recalibration), MF (+ all engineered features), and per-family subsets of F. V2 large-tick |y|-weighted Pearson,
per sub-market, and global V2 metric (other regimes = raw model)."""
import sys, numpy as np, lightgbm as lgb
sys.path.insert(0, '/workspace/cx'); from common import D, splits
Z = np.load(sys.argv[1]); F, y, seq, row, p = Z['F'], Z['y'], Z['seq'], Z['row'], Z['p']
sp = splits(); v1 = np.isin(seq, sp['v1']); v2 = np.isin(seq, sp['v2'])
r = np.random.RandomState(0); v1s = np.unique(seq[v1]); es = np.isin(seq, r.choice(v1s, len(v1s) // 5, replace=False)); fit = v1 & ~es
yc = np.clip(y, -2, 2); C = np.load(D + 'lt_cluster_valid.npy')[seq]; pc = np.clip(p, -2, 2)
P = np.c_[p, p[:, 0] - p[:, 1], p.sum(1), p.max(1)]
def wp(yy, pp):
    yy = np.clip(yy, -2, 2).astype(np.float64); pp = np.clip(pp, -2, 2).astype(np.float64); ww = np.abs(yy); s = ww.sum()
    my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
    return (ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum())
def readout(X, lr=.02, leaves=15, mdl=5000):
    out = pc.copy(); its = []
    for t in range(2):
        prm = dict(objective='regression', learning_rate=lr, num_leaves=leaves, min_data_in_leaf=mdl, feature_fraction=.5, bagging_fraction=.7, bagging_freq=1,
                   lambda_l2=50, verbose=-1, num_threads=16, max_bin=63)
        wt = np.abs(yc[:, t])
        dt = lgb.Dataset(X[fit], yc[fit, t], weight=wt[fit], init_score=pc[fit, t]); dv = lgb.Dataset(X[es], yc[es, t], weight=wt[es], init_score=pc[es, t], reference=dt)
        b = lgb.train(prm, dt, 4000, valid_sets=[dv], callbacks=[lgb.early_stopping(200, verbose=False)])
        out[:, t] = pc[:, t] + b.predict(X); its.append(b.best_iteration)
    return out, its
fam = {'imb/depth(178-195,240-267)': list(range(178, 196)) + list(range(240, 268)), 'queue activity(196-239)': list(range(196, 240)),
       'last-event signature(268-311)': list(range(268, 312)), 'trades(312-335,338,339,345-348,361,362)': list(range(312, 336)) + [338, 339, 345, 346, 347, 348, 361, 362],
       'timing/activity(336-366 rest)': [336, 337, 340, 341, 342, 343, 344, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 363, 364, 365, 366]}
SETS = {'raw': None, 'M': P, 'MF': np.c_[P, F]}
for k_, cols in fam.items(): SETS['M+' + k_] = np.c_[P, F[:, cols]]
PRED = {}
for nm, X in SETS.items():
    q, its = (pc.copy(), [0, 0]) if X is None else readout(X)
    PRED[nm] = q
    cells = ' '.join(f'c{c} {np.mean([wp(yc[v2 & (C == c), t], q[v2 & (C == c), t]) for t in range(2)]):.4f}' for c in (0, 1, 2))
    print(f'{nm:42s} trees {its}  V2 large-tick wp {np.mean([wp(yc[v2, t], q[v2, t]) for t in range(2)]):.4f} | {cells} | V1-es {np.mean([wp(yc[es, t], q[es, t]) for t in range(2)]):.4f}', flush=True)
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); ids = sp['v2']
Pall = sum(np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'][ids].astype(np.float32) for s in (300, 400, 500, 600)) / 4
m = np.asarray(VM[ids]).copy(); m[:, :99] = False; Yall = np.asarray(VY[ids], np.float32); pos = {s: k for k, s in enumerate(ids)}
ii = np.array([pos[s] for s in seq[v2]]); rr = row[v2]
for nm, q in PRED.items():
    Pg = Pall.copy(); Pg[ii, rr] = q[v2]
    print(f'{nm:42s} GLOBAL V2 {np.mean([wp(Yall[..., t][m], Pg[..., t][m]) for t in range(2)]):.5f}', flush=True)
