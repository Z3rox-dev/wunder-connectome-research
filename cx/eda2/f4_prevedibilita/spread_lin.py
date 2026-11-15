"""Is the current spread a LINEAR function of the 22 price-like levels? (touch rows: spread = -(t0+t1)/unit exactly)"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import splits
D = '/workspace/cx/data/'
X = np.load(D + 'valid_x.npy', mmap_mode='r'); Y = np.load(D + 'valid_y.npy', mmap_mode='r'); U = np.load(D + 'valid_unit.npy')
sp = splits(); reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
W = []
for g in range(4):
    R = {}
    for key in ('v1', 'v2'):
        A = []
        for s in [s for s in sp[key] if reg[s] == g][:80]:
            x = np.asarray(X[s, 99:], np.float32); y = np.round(np.asarray(Y[s, 99:]) / U[s])
            t = np.maximum(y[:, 0], y[:, 1]) <= 0; r = np.flatnonzero(t)[::7]
            A.append(np.c_[x[r, 0:22], -(y[r, 0] + y[r, 1])])
        R[key] = np.concatenate(A)
    a, b = R['v1'], R['v2']
    w = np.linalg.lstsq(np.c_[a[:, :22], np.ones(len(a))], a[:, 22], rcond=None)[0]; W.append(w)
    pr = np.c_[b[:, :22], np.ones(len(b))] @ w
    print(f'reg {g}: spread dist V2 {np.unique(b[:, 22], return_counts=True)[1][:5] / len(b)} | linear acc(round) {(np.round(pr) == b[:, 22]).mean():.4f} rmse {np.sqrt(((pr - b[:, 22]) ** 2).mean()):.3f}')
np.save('spread_w.npy', np.array(W))
