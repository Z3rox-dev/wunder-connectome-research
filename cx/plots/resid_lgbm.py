"""Does the GRU leave row-level signal on the table? Fit GBM on its residuals (V1 scored rows), test on V2."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import *
from multiprocessing import Pool
from scipy.signal import lfilter
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); P = np.load('/dev/shm/v_G5_gru256.npy', mmap_mode='r'); sp = splits()
HL = (3, 10, 30, 100, 300, 1000)
def feats(g):
    x = np.asarray(VX[g], dtype=np.float32); m = np.asarray(VM[g]).copy(); m[:99] = False; d = np.diff(x, axis=0, prepend=x[:1])
    out = [x, d]
    for h in HL:
        a = 1 - 0.5 ** (1 / h); out.append(lfilter([a], [1, -(1 - a)], d[:, :52], axis=0).astype(np.float32)); out.append(lfilter([a], [1, -(1 - a)], np.abs(d[:, [0, 22, 33, 44, 48, 52, 74, 96]]), axis=0).astype(np.float32))
    pos = np.arange(len(x), dtype=np.float32)[:, None]
    ev = (x[:, 110] < -5); last = np.maximum.accumulate(np.where(ev, np.arange(len(x)), -1)); since = (np.arange(len(x)) - last).astype(np.float32)[:, None]
    cnt = [lfilter([1 - 0.5 ** (1 / h)], [1, -(0.5 ** (1 / h))], ev.astype(np.float32))[:, None].astype(np.float32) for h in (30, 300, 3000)]
    p = P[g].astype(np.float32)
    F = np.concatenate(out + [pos, since] + cnt + [p], 1)
    return F[m], np.clip(np.asarray(VY[g]), -2, 2)[m], p[m], np.full(m.sum(), g)
if __name__ == '__main__':
    import lightgbm as lgb
    def wc(a, b, w): ma = (w * a).sum() / w.sum(); mb = (w * b).sum() / w.sum(); return (w * (a - ma) * (b - mb)).sum() / np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum())
    with Pool(28) as pool: A = pool.map(feats, sp['v1'], chunksize=8); B = pool.map(feats, sp['v2'][::2], chunksize=8)
    Fa, Ya, Pa = (np.concatenate([a[i] for a in A]) for i in range(3)); Fb, Yb, Pb = (np.concatenate([a[i] for a in B]) for i in range(3)); print(Fa.shape, Fb.shape, flush=True)
    for t in (0, 1):
        w = np.abs(Ya[:, t]).astype(np.float64); base = wc(Yb[:, t].astype(np.float64), np.clip(Pb[:, t], -2, 2).astype(np.float64), np.abs(Yb[:, t]).astype(np.float64))
        h = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=500, subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0, verbose=-1, n_jobs=24).fit(Fa, Ya[:, t] - Pa[:, t], sample_weight=w + 0.05)
        r = h.predict(Fb); res = [(wc(Yb[:, t].astype(np.float64), np.clip(Pb[:, t] + a * r, -2, 2).astype(np.float64), np.abs(Yb[:, t]).astype(np.float64)), a) for a in (0.25, 0.5, 1.0)]
        print(f't{t}: GRU {base:.4f} -> GRU256 + residuo LightGBM ' + '  '.join(f'a={a}: {s:.4f}' for s, a in res), flush=True)
