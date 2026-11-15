"""Hidden signal in i0 flickers? Rows at/after a flicker A-B-A (lags 0..6 from the transient row): features = model prediction (8 LE8T
train-only, unseen valid) + flicker descriptors (signed size of the transient per block: bid px / ask px / bid vol / ask vol / trades,
count of changed cols, lag, regime, a-cols). LightGBM on V1 rows -> V2 rows, |y| weighted; compare WP on those rows and pooled overall."""
import numpy as np, sys, lightgbm as lgb
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); sp = splits()
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
P = sum(np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'].astype(np.float32) for s in (300, 400, 500, 600, 700, 800, 900, 1000)) / 8
BL = [(0, 11), (11, 22), (22, 33), (33, 44), (44, 52)]
rows = []
for i in range(len(U)):
    x = np.asarray(VX[i], np.float32); c = (np.abs(np.diff(x[:, :44], axis=0)) > 1e-4).any(1)
    fl = np.flatnonzero(c[:-1] & c[1:] & (np.abs(x[2:, :44] - x[:-2, :44]) < 1e-4).all(1)) + 1      # transient rows
    if not len(fl): continue
    m_ = np.asarray(VM[i]) > 0; y = np.clip(np.asarray(VY[i], np.float32), -2, 2)
    dB = x[fl] - x[fl - 1]                                                                               # transient deviation
    desc = np.stack([dB[:, a:b].sum(1) for a, b in BL] + [np.abs(dB[:, :44]).sum(1), (np.abs(dB[:, :44]) > 1e-4).sum(1)], 1)
    for lag in range(0, 7):
        r = fl + lag; ok = (r < L) & (r >= 99); r = r[ok]
        if not len(r): continue
        sel = m_[r]; r = r[sel]
        if not len(r): continue
        d = desc[ok][sel]
        rows.append(np.c_[np.full(len(r), i), r, np.full(len(r), lag), np.full(len(r), reg[i]), P[i, r], d, x[r, 104:112], y[r]])
A = np.concatenate(rows); print('rows', len(A), flush=True)
seq = A[:, 0].astype(int); isv1 = np.isin(seq, sp['v1'])
feat = A[:, 2:-2]; Y = A[:, -2:]; base = A[:, 4:6]
def wpc(yy, pp):
    ww = np.abs(yy); S = ww.sum(); my, mp = (ww * yy).sum() / S, (ww * pp).sum() / S
    return (ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum())
for fit, ev in ((isv1, ~isv1), (~isv1, isv1)):
    res = []
    for t in range(2):
        g = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
        g.fit(feat[fit], Y[fit, t] - base[fit, t], sample_weight=np.abs(Y[fit, t]) + 1e-3)
        pn = base[ev, t] + g.predict(feat[ev])
        res.append((wpc(Y[ev, t], np.clip(base[ev, t], -2, 2)), wpc(Y[ev, t], np.clip(pn, -2, 2))))
    print('fit->eval: flicker rows base %.4f  gbm-corrected %.4f  (t0 %.4f->%.4f, t1 %.4f->%.4f)' % (np.mean([r[0] for r in res]), np.mean([r[1] for r in res]), res[0][0], res[0][1], res[1][0], res[1][1]), flush=True)
