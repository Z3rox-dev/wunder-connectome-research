"""Label every large-tick sequence (train fit + valid) with the k=3 sub-market clusters of markets_large.py; save data/lt_cluster_{train,valid}.npy (-1 = not large tick)
and subsets for the cluster-1 fine-tune test: data/subset_c1.npy (fit large-tick seqs in cluster 1) and data/subset_c1ctrl.npy (random large-tick fit seqs, same size)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.decomposition import PCA; from sklearn.cluster import KMeans
X, _ = load('train'); VX, _ = load('valid'); U = np.load(D + 'train_unit.npy'); UV = np.load(D + 'valid_unit.npy'); sp = splits()
def stats(A, i):
    x = np.asarray(A[i, :2000, :104], np.float32); d = np.diff(x, axis=0); return np.r_[np.median(x, 0), x.std(0), (np.abs(d) > 1e-6).mean(0)]
rs = np.random.RandomState(0); tr = rs.choice(np.where(np.abs(U - 0.657) < 0.03)[0], 1200, replace=False)
F = np.array([stats(X, i) for i in tr]); mu, sd = F.mean(0), F.std(0) + 1e-6
pca = PCA(10, random_state=0).fit((F - mu) / sd); km = KMeans(3, n_init=10, random_state=0).fit(pca.transform((F - mu) / sd))
lt_tr = np.full(len(U), -1); bt = np.where(np.abs(U - 0.657) < 0.03)[0]
for j in range(0, len(bt), 500):
    ids = bt[j:j + 500]; lt_tr[ids] = km.predict(pca.transform((np.array([stats(X, i) for i in ids]) - mu) / sd))
lt_va = np.full(len(UV), -1); bv = np.where(np.abs(UV - 0.657) < 0.03)[0]; lt_va[bv] = km.predict(pca.transform((np.array([stats(VX, i) for i in bv]) - mu) / sd))
np.save(D + 'lt_cluster_train.npy', lt_tr); np.save(D + 'lt_cluster_valid.npy', lt_va)
fit = sp['fit']; c1 = fit[lt_tr[fit] == 1]; ctrl = np.sort(rs.choice(fit[lt_tr[fit] >= 0], len(c1), replace=False))
np.save(D + 'subset_c1.npy', np.sort(c1)); np.save(D + 'subset_c1ctrl.npy', ctrl)
print('train large-tick per cluster', np.bincount(lt_tr[lt_tr >= 0]).tolist(), '| valid', np.bincount(lt_va[lt_va >= 0]).tolist(), '| c1 fit seqs', len(c1))
