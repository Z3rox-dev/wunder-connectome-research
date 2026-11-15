"""Row-level metric test of the 'regime indicators' (run vs touch angle): large-tick scored rows, all valid, train-only T12H pair.
LightGBM regression of y (per target, |y| weights) on [p0, p1] vs [p0, p1, indicators], 2-fold by SEQUENCE; metric = large-tick weighted Pearson."""
import numpy as np, sys, lightgbm as lgb
sys.path.insert(0, '/workspace/cx'); from common import *
VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); lt = np.load(D + 'lt_cluster_valid.npy')
P = (np.load('/dev/shm/q_T12H_s96.npz')['v'].astype(np.float32) + np.load('/dev/shm/q_T12H_s197.npz')['v'].astype(np.float32)) / 2
cf = np.load('/workspace/cx/plots/png/event_dir_coef.npy'); Wc, bc = cf[:-1], cf[-1]
rows = []
for i in np.where(lt >= 0)[0]:
    x = np.asarray(VX[i], np.float32); y = np.clip(np.asarray(VY[i], np.float32), -2, 2); m = np.asarray(VM[i]).copy(); m[:99] = False
    if not m.any(): continue
    ch = np.where(x[:, 110] < -5)[0]; ch = ch[ch >= 2]; idx = np.arange(L)
    cnt = lambda w: np.searchsorted(ch, idx, side='right') - np.searchsorted(ch, idx - w, side='right')
    if len(ch):
        edir = np.sign(np.c_[x[ch, 0:44] - x[ch - 1, 0:44], x[ch, 0:44], x[ch - 1, 0:44]] @ Wc + bc); streak = np.ones(len(ch))
        for k in range(1, len(ch)):
            if edir[k] == edir[k - 1] and ch[k] - ch[k - 1] <= 100: streak[k] = streak[k - 1] + 1
        sshare = np.array([(streak[max(0, k - 19):k + 1] >= 2).mean() for k in range(len(ch))]); jj = np.searchsorted(ch, idx, side='right') - 1
        stk = np.where(jj >= 0, streak[np.maximum(jj, 0)], 0); ssh = np.where(jj >= 0, sshare[np.maximum(jj, 0)], 0)
    else: stk = ssh = np.zeros(L)
    i1c = np.r_[0, (np.abs(np.diff(x[:, 52:104], axis=0)) > 1e-6).any(1)].astype(np.float32); i1c50 = np.convolve(i1c, np.ones(50), 'full')[:L]
    F = np.c_[P[i], cnt(200), cnt(1000), stk, ssh, x[:, 104], x[:, 106], x[:, 107], x[:, 109], x[:, 110], x[:, 111], i1c50]
    rows.append(np.c_[np.full(m.sum(), i), F[m], y[m]])
A = np.concatenate(rows); seq = A[:, 0]; X = A[:, 1:-2]; Y = A[:, -2:]; fold = (seq % 2).astype(int)
def wp(y, q):
    w = np.abs(y); s = w.sum(); my, mq = (w * y).sum() / s, (w * q).sum() / s
    return (w * (y - my) * (q - mq)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (q - mq) ** 2).sum())
print('rows', len(A), '| model alone', round(np.mean([wp(Y[:, t], X[:, t]) for t in range(2)]), 4))
for tag, cols in (('gbm [p0,p1]', [0, 1]), ('gbm [p0,p1 + regime indicators]', list(range(X.shape[1])))):
    sc = []
    for t in range(2):
        q = np.zeros(len(A))
        for f in range(2):
            tr, te = fold != f, fold == f
            g = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=63, min_child_samples=1000, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
            g.fit(X[tr][:, cols], Y[tr, t], sample_weight=np.abs(Y[tr, t])); q[te] = g.predict(X[te][:, cols])
        sc.append(wp(Y[:, t], q))
    print(f'{tag:34s} held-out large-tick corr {np.mean(sc):.4f}', flush=True)
