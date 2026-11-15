"""Does the CAUSAL pattern of scored rows (need_prediction, given by the API at each row) carry information on y beyond the model?
V2 scored rows, routed proxy p; LightGBM residual test with sequence 2-fold: [p, regime] vs [p, regime, mask features]."""
import numpy as np, sys, lightgbm as lgb
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
def load(n): return np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32)
P = np.where((reg == 3)[:, None, None], (load('VAlx_s96') + load('VAlx_s197')) / 2, (load('VAkr_s96') + load('VAkr_s197')) / 2)
rows = []
for i in v2:
    m = np.asarray(VM[i]).astype(np.float32); m[:99] = 0; idx = np.arange(L)
    prev = np.r_[0, m[:-1]]
    last = np.maximum.accumulate(np.where(np.r_[0, m[:-1]] > 0, idx - 1, -1)); gap = np.where(last >= 0, idx - last, 5000)
    run = np.zeros(L); c = 0
    for t in range(L): c = c + 1 if m[t] > 0 else 0; run[t] = c
    cs = np.cumsum(m); cnt = lambda k: cs - np.r_[np.zeros(k), cs[:-k]]
    frac = cs / np.maximum(idx - 98, 1)
    k = m > 0; y = np.clip(np.asarray(VY[i], np.float32)[k], -2, 2); p = np.clip(P[i][k], -2, 2)
    rows.append(np.c_[np.full(k.sum(), i), np.full(k.sum(), reg[i]), p, prev[k], np.log1p(gap[k]), run[k], cnt(20)[k], cnt(100)[k], cnt(1000)[k], frac[k], y])
R = np.concatenate(rows); seq = R[:, 0]; X0 = R[:, 1:4]; Xm = R[:, 1:11]; Y = R[:, 11:13]
def wp(y, q):
    w = np.abs(y); s = w.sum(); my, mq = (w * y).sum() / s, (w * q).sum() / s
    return (w * (y - my) * (q - mq)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (q - mq) ** 2).sum())
fold = (seq % 2).astype(int)
print('model p alone:', np.mean([wp(Y[:, t], R[:, 2 + t]) for t in range(2)]).round(5))
for nm, X in (('gbm [p, regime]', X0), ('gbm [p, regime, mask feats]', Xm)):
    sc = []
    for t in range(2):
        q = np.zeros(len(Y))
        for f in range(2):
            tr, te = fold != f, fold == f
            g = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.8, subsample_freq=1, verbose=-1)
            g.fit(X[tr], Y[tr, t], sample_weight=np.abs(Y[tr, t])); q[te] = g.predict(X[te])
        sc.append(wp(Y[:, t], q))
    print(nm, np.mean(sc).round(5), flush=True)
