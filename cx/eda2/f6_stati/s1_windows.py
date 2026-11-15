"""Rebuild markets_label.py PCA+KMeans (k=3) exactly, verify against lt_cluster_*.npy, then label sliding 2000-row windows
(ends 2000..20000 step 1000) for every large-tick sequence (train+valid) and compute interpretable per-window descriptors."""
import numpy as np, sys, os
from multiprocessing import Pool
sys.path.insert(0, '/workspace/cx'); from common import D, splits
from sklearn.decomposition import PCA; from sklearn.cluster import KMeans
X = np.load(D + 'train_x.npy', mmap_mode='r'); VX = np.load(D + 'valid_x.npy', mmap_mode='r')
Y = np.load(D + 'train_y.npy', mmap_mode='r'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
U = np.load(D + 'train_unit.npy'); UV = np.load(D + 'valid_unit.npy')
SW = np.load('/workspace/cx/eda2/f4_prevedibilita/spread_w.npy')[3]
def stats_x(x): d = np.diff(x, axis=0); return np.r_[np.median(x, 0), x.std(0), (np.abs(d) > 1e-6).mean(0)]
rs = np.random.RandomState(0); tr = rs.choice(np.where(np.abs(U - 0.657) < 0.03)[0], 1200, replace=False)
F = np.array([stats_x(np.asarray(X[i, :2000, :104], np.float32)) for i in tr]); mu, sd = F.mean(0), F.std(0) + 1e-6
pca = PCA(10, random_state=0).fit((F - mu) / sd); km = KMeans(3, n_init=10, random_state=0).fit(pca.transform((F - mu) / sd))
ENDS = np.arange(2000, 20001, 1000)
def work(arg):
    which, i = arg
    A, YY = (X, Y) if which == 0 else (VX, VY)
    x = np.asarray(A[i], np.float32); y = np.round(np.asarray(YY[i], np.float32) / 0.657 * 0.657 / (U[i] if which == 0 else UV[i])).astype(int)
    m = np.asarray(VM[i]) if which == 1 else np.ones(len(x), bool)
    feats = np.array([stats_x(x[e - 2000:e, :104]) for e in ENDS])
    lab = km.predict(pca.transform((feats - mu) / sd)); dist = km.transform(pca.transform((feats - mu) / sd))
    sp = np.maximum(1, np.round(np.c_[x[:, :22], np.ones(len(x))] @ SW))
    ch_i1p = np.r_[False, (np.abs(np.diff(x[:, 52:74], axis=0)) > 1e-6).any(1)]
    ch_i1v = np.r_[False, (np.abs(np.diff(x[:, 74:96], axis=0)) > 1e-6).any(1)]
    ev = np.r_[False, x[1:, 110] < -5]; tradei0 = x[:, 109] < -5
    run = y.max(1) > 0; k = y.max(1)
    desc = []
    for e in ENDS:
        s = slice(e - 2000, e); mm = m[s] & (np.arange(e - 2000, e) >= 99)
        w = np.abs(np.clip(y[s] * (U[i] if which == 0 else UV[i]), -2, 2)).sum(1)
        desc.append([ch_i1p[s].mean(), ch_i1v[s].mean(), ev[s].mean(), tradei0[s].mean(), (sp[s] > 1).mean(),
                     x[s, 104].mean(), x[s, 106].mean(), x[s, 107].mean(), x[s, 109].mean(), x[s, 111].mean(),
                     x[s, 22:44].mean(), x[s, 74:96].mean(), m[s].mean(), w.mean(), (w * run[s]).sum() / max(w.sum(), 1e-9),
                     k[s][run[s]].mean() if run[s].any() else np.nan,
                     (w[mm] * run[s][mm]).sum() / max(w[mm].sum(), 1e-9) if mm.any() else np.nan])
    return lab, dist, np.array(desc, np.float32)
if __name__ == '__main__':
    lt_tr = np.load(D + 'lt_cluster_train.npy'); lt_va = np.load(D + 'lt_cluster_valid.npy')
    bt = np.where(np.abs(U - 0.657) < 0.03)[0]; bv = np.where(np.abs(UV - 0.657) < 0.03)[0]
    # verify on first window (rows 0..2000) == original labels
    with Pool(16) as p: rv = p.map(work, [(1, i) for i in bv], chunksize=4)
    labv = np.array([r[0] for r in rv]); print('valid: first-window label == lt_cluster_valid:', (labv[:, 0] == lt_va[bv]).mean(), flush=True)
    with Pool(16) as p: rt = p.map(work, [(0, i) for i in bt], chunksize=4)
    labt = np.array([r[0] for r in rt]); print('train: first-window label == lt_cluster_train:', (labt[:, 0] == lt_tr[bt]).mean(), flush=True)
    np.savez('windows.npz', ends=ENDS, bt=bt, bv=bv, labt=labt, labv=labv, distt=np.array([r[1] for r in rt]), distv=np.array([r[1] for r in rv]),
             desct=np.array([r[2] for r in rt]), descv=np.array([r[2] for r in rv]))
    print('saved')
