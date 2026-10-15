"""Is the non-linear target relation of the price-like columns just regime identity? Repeat the decile test within each regime."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import *
X, Y = load('train'); UT = np.load(D + 'train_unit.npy'); reg = np.argmin(np.abs(UT[:, None] - np.array((0.125, 0.241, 0.469, 0.657))[None]), 1)
rng = np.random.default_rng(7); idx = np.sort(rng.choice(10607, 400, replace=False))
xs, ys, rs = [], [], []
for g in idx:
    x = np.asarray(X[g], dtype=np.float32); xs.append(x[99::10]); ys.append(np.clip(np.asarray(Y[g][99::10]), -2, 2)); rs.append(np.full(len(x[99::10]), reg[g]))
x = np.concatenate(xs); y = np.concatenate(ys); r = np.concatenate(rs)
def wc(a, b, w): ma = (w * a).sum() / w.sum(); mb = (w * b).sum() / w.sum(); return (w * (a - ma) * (b - mb)).sum() / np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum() + 1e-12)
def nl(c, yy, w):
    q = np.quantile(c, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q[1:-1], c), 0, 9)
    mt = np.array([(w[b == k] * yy[b == k]).sum() / max(w[b == k].sum(), 1e-9) for k in range(10)]); return abs(wc(mt[b], yy, w)), abs(wc(c, yy, w))
cols = [('i0_p2', 2), ('i0_p4', 4), ('i0_p13', 13), ('i0_p7', 7), ('i0_p3', 3), ('i0_p0', 0), ('i0_dp2', 46), ('i0_dv0', 48), ('i0_v0', 22), ('i0_v17', 39), ('i1_p1', 53)]
print('colonna   | per regime 0..3: corr non lineare (lineare)')
for n, j in cols:
    out = []
    for k in range(4):
        m = r == k; a, b = nl(x[m, j], y[m, 0], np.abs(y[m, 0])); out.append(f'{a:.3f} ({b:.3f})')
    print(f'{n:9s} | ' + '  '.join(out))
