"""Large tick: sub-markets from per-sequence stats (first 2000 rows) -> k-means k=3 fit on train large-tick seqs; V2 large-tick corr per cluster (VAlx pair)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.decomposition import PCA; from sklearn.cluster import KMeans
X, _ = load('train'); VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32)
U = np.load(D + 'train_unit.npy'); UV = np.load(D + 'valid_unit.npy'); v2 = splits()['v2']
def stats(A, i):
    x = np.asarray(A[i, :2000, :104], np.float32); d = np.diff(x, axis=0); return np.r_[np.median(x, 0), x.std(0), (np.abs(d) > 1e-6).mean(0)]
rs = np.random.RandomState(0); tr = rs.choice(np.where(np.abs(U - 0.657) < 0.03)[0], 1200, replace=False)
F = np.array([stats(X, i) for i in tr]); mu, sd = F.mean(0), F.std(0) + 1e-6
pca = PCA(10, random_state=0).fit((F - mu) / sd); km = KMeans(3, n_init=10, random_state=0).fit(pca.transform((F - mu) / sd))
big = v2[np.abs(UV[v2] - 0.657) < 0.03]; lab = km.predict(pca.transform((np.array([stats(VX, i) for i in big]) - mu) / sd))
P = (np.load('/dev/shm/q_VAlx_s96.npz')['v'].astype(np.float32) + np.load('/dev/shm/q_VAlx_s197.npz')['v'].astype(np.float32)) / 2
def wp(ids):
    ys, ps = [], []
    for i in ids:
        k = (VM[i] * (np.arange(L) >= 99)) > 0; ys.append(np.clip(np.asarray(VY[i], np.float32)[k], -2, 2)); ps.append(np.clip(P[i][k], -2, 2))
    y, p = np.concatenate(ys), np.concatenate(ps); o = []
    for t in range(2):
        w = np.abs(y[:, t]); s = w.sum(); my, mp = (w * y[:, t]).sum() / s, (w * p[:, t]).sum() / s
        o.append((w * (y[:, t] - my) * (p[:, t] - mp)).sum() / np.sqrt((w * (y[:, t] - my) ** 2).sum() * (w * (p[:, t] - mp) ** 2).sum()))
    return np.mean(o), np.abs(y).sum()
tot = wp(big)[1]
print('train cluster sizes', np.bincount(km.labels_).tolist(), '| V2 large-tick seqs per cluster', np.bincount(lab, minlength=3).tolist())
for c in range(3):
    s, w = wp(big[lab == c]); print(f'cluster {c}: {np.sum(lab == c)} seqs, weight share {w / tot:.3f}, large-tick corr {s:.4f}')
print('all', round(wp(big)[0], 4))
print('\ncharacterise clusters (V2 large-tick seqs): quote-change rate, i1 change rate, mean |y| scored, scored share, top distinguishing stats')
for c in range(3):
    ids = big[lab == c]; qc, i1c, ay, sc = [], [], [], []
    for i in ids:
        x = np.asarray(VX[i], np.float32); qc.append((x[99:, 110] < -5).mean()); i1c.append((np.abs(np.diff(x[:, 52:104], axis=0)) > 1e-6).any(1).mean())
        k = (VM[i] * (np.arange(L) >= 99)) > 0; ay.append(np.abs(np.asarray(VY[i], np.float32)[k]).mean() if k.any() else np.nan); sc.append(k.mean())
    print(f'cluster {c}: i0 quote-change rate {np.mean(qc):.3f}  i1 row-change rate {np.mean(i1c):.3f}  mean |y| {np.nanmean(ay):.3f}  scored share {np.mean(sc):.3f}')
C = km.cluster_centers_; Zc = pca.inverse_transform(C); names = [f'med{j}' for j in range(104)] + [f'std{j}' for j in range(104)] + [f'chg{j}' for j in range(104)]
diff = Zc[1] - (Zc[0] + Zc[2]) / 2; top = np.argsort(-np.abs(diff))[:10]
print('cluster 1 vs others, top standardized differences:', [(names[j], round(float(diff[j]), 2)) for j in top])
