"""Fit (as plots/markets_large.py) and export the large-tick sub-market classifier for a streaming probe: stats of the first 2000 rows ->
standardise -> PCA(10) -> nearest of 3 k-means centres. Checks agreement with data/lt_cluster_valid.npy. Output runs/c1_probe.npz."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.decomposition import PCA; from sklearn.cluster import KMeans
X, _ = load('train'); VX, _ = load('valid'); U = np.load(D + 'train_unit.npy'); UV = np.load(D + 'valid_unit.npy')
def stats(A, i):
    x = np.asarray(A[i, :2000, :104], np.float32); d = np.diff(x, axis=0); return np.r_[np.median(x, 0), x.std(0), (np.abs(d) > 1e-6).mean(0)]
rs = np.random.RandomState(0); tr = rs.choice(np.where(np.abs(U - 0.657) < 0.03)[0], 1200, replace=False)
F = np.array([stats(X, i) for i in tr]); mu, sd = F.mean(0), F.std(0) + 1e-6
pca = PCA(10, random_state=0).fit((F - mu) / sd); km = KMeans(3, n_init=10, random_state=0).fit(pca.transform((F - mu) / sd))
bigv = np.where(np.abs(UV - 0.657) < 0.03)[0]; FV = np.array([stats(VX, i) for i in bigv])
lab = km.predict(pca.transform((FV - mu) / sd)); ref = np.load(D + 'lt_cluster_valid.npy')[bigv]
# manual nearest-centre (what the probe computes)
Z = ((FV - mu) / sd - pca.mean_) @ pca.components_.T; man = np.argmin(((Z[:, None, :] - km.cluster_centers_[None]) ** 2).sum(-1), 1)
print('agreement with lt_cluster_valid:', (lab == ref).mean(), '| manual == sklearn:', (man == lab).mean(), '| counts', np.bincount(lab, minlength=3))
np.savez('/workspace/cx/runs/c1_probe.npz', mu=mu, sd=sd, pmean=pca.mean_, pcomp=pca.components_, cent=km.cluster_centers_)
