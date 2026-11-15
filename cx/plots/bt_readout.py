"""Large-tick hidden-information probe, step 3: metric readout. LightGBM regression of clip(y_t) with weight |clip(y_t)| (-> E[|y|y]/E[|y|])
on V1 (early stop on 20% of V1 sequences), scored on V2 with the |y|-weighted Pearson: raw model vs GBM(M) vs GBM(M+F) [vs GBM(M+F subset)],
per large-tick sub-market (lt_cluster c0/c1/c2) and on the GLOBAL V2 metric (large-tick V2 rows replaced, other regimes = raw model)."""
import sys, numpy as np, lightgbm as lgb
sys.path.insert(0, '/workspace/cx'); from common import D, splits
Z = np.load(sys.argv[1]); F, y, seq, row, p = Z['F'], Z['y'], Z['seq'], Z['row'], Z['p']
sp = splits(); v1 = np.isin(seq, sp['v1']); v2 = np.isin(seq, sp['v2'])
r = np.random.RandomState(0); v1s = np.unique(seq[v1]); es = np.isin(seq, r.choice(v1s, len(v1s) // 5, replace=False)); fit = v1 & ~es
yc = np.clip(y, -2, 2); C = np.load(D + 'lt_cluster_valid.npy')[seq]
P = np.c_[p, p[:, 0] - p[:, 1], p.sum(1), p.max(1)]
def wp(yy, pp):
    yy = np.clip(yy, -2, 2).astype(np.float64); pp = np.clip(pp, -2, 2).astype(np.float64); ww = np.abs(yy); s = ww.sum()
    my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
    return (ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum())
def readout(X, lr=.03, leaves=31, mdl=2000):
    out = np.zeros((len(y), 2), np.float32); its = []
    for t in range(2):
        prm = dict(objective='regression', learning_rate=lr, num_leaves=leaves, min_data_in_leaf=mdl, feature_fraction=.5, bagging_fraction=.7, bagging_freq=1,
                   lambda_l2=10, verbose=-1, num_threads=16, max_bin=63)
        wt = np.abs(yc[:, t])
        dt = lgb.Dataset(X[fit], yc[fit, t], weight=wt[fit]); dv = lgb.Dataset(X[es], yc[es, t], weight=wt[es], reference=dt)
        b = lgb.train(prm, dt, 4000, valid_sets=[dv], callbacks=[lgb.early_stopping(150, verbose=False)])
        out[:, t] = b.predict(X); its.append(b.best_iteration)
    return out, its
sel = sys.argv[3].split(',') if len(sys.argv) > 3 else []
SETS = {'raw': None, 'M': P, 'MF': np.c_[P, F]}
if sel: SETS['Msub'] = np.c_[P, F[:, [int(c) for c in sel]]]
PRED = {}
for nm, X in SETS.items():
    q, its = (p.copy(), [0, 0]) if X is None else readout(X)
    PRED[nm] = q
    cells = ' '.join(f'c{c} {np.mean([wp(yc[v2 & (C == c), t], q[v2 & (C == c), t]) for t in range(2)]):.4f}' for c in (0, 1, 2))
    print(f'{nm:5s} trees {its}  V2 large-tick wp {np.mean([wp(yc[v2, t], q[v2, t]) for t in range(2)]):.4f} (t0 {wp(yc[v2, 0], q[v2, 0]):.4f} t1 {wp(yc[v2, 1], q[v2, 1]):.4f}) | {cells} | V1-es {np.mean([wp(yc[es, t], q[es, t]) for t in range(2)]):.4f}', flush=True)
# global V2 metric: all regimes, scored rows >= 99
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); ids = sp['v2']
Pall = sum(np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'][ids].astype(np.float32) for s in (300, 400, 500, 600)) / 4
m = np.asarray(VM[ids]).copy(); m[:, :99] = False; Yall = np.asarray(VY[ids], np.float32)
pos = {s: k for k, s in enumerate(ids)}
for nm, q in PRED.items():
    Pg = Pall.copy(); k = v2
    Pg[np.array([pos[s] for s in seq[k]]), row[k]] = q[k]
    print(f'{nm:5s} GLOBAL V2 {np.mean([wp(Yall[..., t][m], Pg[..., t][m]) for t in range(2)]):.5f}', flush=True)
np.savez(sys.argv[2], **PRED, v2=v2)
