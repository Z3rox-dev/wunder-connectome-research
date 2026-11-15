"""Sub-market c1 (large tick, very active i1): do recent i1 moves carry information on i0's targets beyond the model?
Train-only model pair T12H (valid fully out-of-sample), all valid c1 seqs, scored rows; LightGBM with sequence 2-fold:
[p, regime-free] vs [p + i1 price/trade change sums over 1/5/20/100 rows]. Control: same on cluster 0+2 seqs."""
import numpy as np, sys, lightgbm as lgb
sys.path.insert(0, '/workspace/cx'); from common import *
VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); lt = np.load(D + 'lt_cluster_valid.npy')
P = (np.load('/dev/shm/q_T12H_s96.npz')['v'].astype(np.float32) + np.load('/dev/shm/q_T12H_s197.npz')['v'].astype(np.float32)) / 2
def build(ids):
    R = []
    for i in ids:
        m = np.asarray(VM[i]).copy(); m[:99] = False
        if not m.any(): continue
        x = np.asarray(VX[i], np.float32); d = np.r_[np.zeros((1, 112), np.float32), np.diff(x, axis=0)]
        c = np.cumsum(d[:, 52:104], 0); feats = []
        for w in (1, 5, 20, 100):
            s = c - np.r_[np.zeros((w, 52)), c[:-w]]; feats.append(s)
        F = np.concatenate(feats, 1)[m]
        R.append(np.c_[np.full(m.sum(), i), np.clip(P[i][m], -2, 2), F, np.clip(np.asarray(VY[i], np.float32)[m], -2, 2)])
    return np.concatenate(R)
def wp(y, q):
    w = np.abs(y); s = w.sum(); my, mq = (w * y).sum() / s, (w * q).sum() / s
    return (w * (y - my) * (q - mq)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (q - mq) ** 2).sum())
for nm, ids in (('c1 (active i1)', np.where(lt == 1)[0]), ('c0+c2', np.where((lt == 0) | (lt == 2))[0][::2])):
    R = build(ids); seq = R[:, 0]; Y = R[:, -2:]; fold = (seq % 2).astype(int); base = np.mean([wp(Y[:, t], R[:, 1 + t]) for t in range(2)])
    out = [f'{nm}: seqs {len(np.unique(seq))} rows {len(R)} | model alone {base:.4f}']
    for tag, X in (('gbm[p]', R[:, 1:3]), ('gbm[p+i1 moves]', R[:, 1:-2])):
        sc = []
        for t in range(2):
            q = np.zeros(len(R))
            for f in range(2):
                tr, te = fold != f, fold == f
                g = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, verbose=-1)
                g.fit(X[tr], Y[tr, t], sample_weight=np.abs(Y[tr, t])); q[te] = g.predict(X[te])
            sc.append(wp(Y[:, t], q))
        out.append(f'{tag} {np.mean(sc):.4f}')
    print(' | '.join(out), flush=True)
