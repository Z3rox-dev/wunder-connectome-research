"""How many distinct 'markets' (instrument pairs) hide inside the 4 tick regimes? Per-sequence statistics (column medians and std over the
first 2000 rows) of train sequences -> PCA -> k-means silhouette per regime; also i1 tick-like unit from i1 price changes."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.decomposition import PCA; from sklearn.cluster import KMeans; from sklearn.metrics import silhouette_score
X, _ = load('train'); U = np.load(D + 'train_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
rs = np.random.RandomState(0); ids = np.concatenate([rs.choice(np.where(reg == g)[0], 400, replace=False) for g in range(4)])
F = []
for i in ids:
    x = np.asarray(X[i, :2000, :104], np.float32); d = np.diff(x, axis=0)
    F.append(np.r_[np.median(x, 0), x.std(0), (np.abs(d) > 1e-6).mean(0)])
F = np.array(F); F = (F - F.mean(0)) / (F.std(0) + 1e-6); rg = reg[ids]
for g in range(4):
    Z = PCA(10, random_state=0).fit_transform(F[rg == g]); out = []
    for k in (2, 3, 4, 6, 8):
        lab = KMeans(k, n_init=5, random_state=0).fit_predict(Z); out.append(f'k{k} sil {silhouette_score(Z, lab):.3f} sizes {sorted(np.bincount(lab).tolist(), reverse=True)}')
    print(f'regime {g}:', ' | '.join(out))
# i1 side only: does i1 look like several instruments?
Fi1 = F[:, list(range(52, 104)) + list(range(104 + 52, 208)) + list(range(208 + 52, 312))]
Z = PCA(10, random_state=0).fit_transform(Fi1)
for k in (2, 3, 4, 6): lab = KMeans(k, n_init=5, random_state=0).fit_predict(Z); print(f'i1 stats all regimes k{k} sil {silhouette_score(Z, lab):.3f}; cross-tab with i0 regime:', [np.bincount(lab[rg == g], minlength=k).tolist() for g in range(4)])
