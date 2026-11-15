"""Tick .125 (highest exchange rate): hidden sub-markets? k-means k=3 on per-sequence stats (first 2000 rows) of train tick-.125 seqs;
V2 corr per cluster (VAkr pair) + characterisation; also per-sequence corr spread."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.decomposition import PCA; from sklearn.cluster import KMeans
X, _ = load('train'); VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32)
U = np.load(D + 'train_unit.npy'); UV = np.load(D + 'valid_unit.npy'); v2 = splits()['v2']
def stats(A, i):
    x = np.asarray(A[i, :2000, :104], np.float32); d = np.diff(x, axis=0); return np.r_[np.median(x, 0), x.std(0), (np.abs(d) > 1e-6).mean(0)]
rs = np.random.RandomState(0); tr = rs.choice(np.where(np.abs(U - 0.125) < 0.03)[0], 1200, replace=False)
F = np.array([stats(X, i) for i in tr]); mu, sd = F.mean(0), F.std(0) + 1e-6
pca = PCA(10, random_state=0).fit((F - mu) / sd); km = KMeans(3, n_init=10, random_state=0).fit(pca.transform((F - mu) / sd))
ids = np.where(np.abs(UV - 0.125) < 0.03)[0]; lab = km.predict(pca.transform((np.array([stats(VX, i) for i in ids]) - mu) / sd))
np.save(D + 'r0_cluster_valid_ids.npy', np.c_[ids, lab])
P = (np.load('/dev/shm/q_VAkr_s96.npz')['v'].astype(np.float32) + np.load('/dev/shm/q_VAkr_s197.npz')['v'].astype(np.float32)) / 2
Pt = (np.load('/dev/shm/q_T12H_s96.npz')['v'].astype(np.float32) + np.load('/dev/shm/q_T12H_s197.npz')['v'].astype(np.float32)) / 2
def wp(sel, PP):
    ys, ps = [], []
    for i in sel:
        k = (VM[i] * (np.arange(L) >= 99)) > 0; ys.append(np.clip(np.asarray(VY[i], np.float32)[k], -2, 2)); ps.append(np.clip(PP[i][k], -2, 2))
    y, p = np.concatenate(ys), np.concatenate(ps); o = []
    for t in range(2):
        w = np.abs(y[:, t]); s = w.sum(); my, mp = (w * y[:, t]).sum() / s, (w * p[:, t]).sum() / s
        o.append((w * (y[:, t] - my) * (p[:, t] - mp)).sum() / np.sqrt((w * (y[:, t] - my) ** 2).sum() * (w * (p[:, t] - mp) ** 2).sum()))
    return np.mean(o), np.abs(y).sum()
tot = wp(ids, Pt)[1]
print('train cluster sizes', np.bincount(km.labels_).tolist(), '| valid', np.bincount(lab, minlength=3).tolist())
for c in range(3):
    sel = ids[lab == c]; a, w = wp(sel, Pt); sv2 = np.array([i for i in sel if i in set(v2.tolist())]); b = wp(sv2, P)[0] if len(sv2) else np.nan
    qc = np.mean([(np.asarray(VX[i, 99:, 110]) < -5).mean() for i in sel[:60]]); i1c = np.mean([(np.abs(np.diff(np.asarray(VX[i, :, 52:104], np.float32), axis=0)) > 1e-6).any(1).mean() for i in sel[:60]])
    print(f'cluster {c}: {len(sel)} seqs, weight share {w / tot:.3f} | train-only T12H corr (all valid) {a:.4f} | VAkr corr (V2) {b:.4f} | i0 quote-change rate {qc:.3f} i1 row-change {i1c:.3f}')
