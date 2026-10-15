import sys, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import *
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
Z = np.load('/dev/shm/seq_level.npz'); UV = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(UV[:, None] - np.array((0.125, 0.241, 0.469, 0.657))[None]), 1)
z = np.load('/dev/shm/q_Q1.npz'); P = np.clip(z['v'].astype(np.float32), -2, 2); VY = np.clip(np.asarray(np.load(D + 'valid_y.npy', mmap_mode='r')[:]), -2, 2); M = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).copy(); M[:, :99] = False
def wc(a, b, w): ma = (w * a).sum() / w.sum(); mb = (w * b).sum() / w.sum(); return (w * (a - ma) * (b - mb)).sum() / np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum())
def score(y, p, w): return wc(y.astype(np.float64), p.astype(np.float64), w)
mt, wt = Z['t20000_m'], Z['t20000_w']; mv, wv = Z['v20000_m'], Z['v20000_w']
for n in (20000, 5000, 1000):
    Ft, Fv = Z[f't{n}_f'], Z[f'v{n}_f']; res = []
    for t in (0, 1):
        h = HGB(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0).fit(Ft, mt[:, t], sample_weight=wt[:, t]); mh = h.predict(Fv)
        y = VY[..., t]; p = P[..., t]; w = np.abs(y) * M; W = w.sum(1); mp = (w * p).sum(1) / np.maximum(W, 1e-9)
        base = score(y, p, w); orc = score(y, p - mp[:, None] + mv[:, t][:, None], w); new = score(y, p - mp[:, None] + mh[:, None], w)
        best = max((score(y, p + a * (mh - mp)[:, None], w), a) for a in (0.25, 0.5, 0.75, 1.0))
        res.append(f't{t}: corr medie modello {wc(mv[:, t], mp, W):.3f} -> aggregati {wc(mv[:, t], mh, W):.3f} (regime 3: {wc(mv[reg == 3, t], mp[reg == 3], W[reg == 3]):.3f} -> {wc(mv[reg == 3, t], mh[reg == 3], W[reg == 3]):.3f}) | score {base:.4f} -> sostituendo la media {new:.4f}, miglior miscela a={best[1]} {best[0]:.4f} (oracolo {orc:.4f})')
    print(f'aggregati sulle prime {n} righe:'); print('  ' + '\n  '.join(res), flush=True)
