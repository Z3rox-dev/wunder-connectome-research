"""kNN regressor (row features + short history summaries), standardised + PCA, on scored-like rows; alone and blended with the GRU, valid V2."""
import sys, numpy as np, time
sys.path.insert(0, '/workspace/cx')
from common import *
from scipy.signal import lfilter
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsRegressor
X, Y = load('train'); VX, VY = load('valid'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); sp = splits()
G = np.load('/dev/shm/v_G5_gru256.npy', mmap_mode='r')
def feats(x):
    d = np.diff(x, axis=0, prepend=x[:1]); out = [x, d]
    for h in (5, 30, 200): a = 1 - 0.5 ** (1 / h); out.append(lfilter([a], [1, -(1 - a)], d, axis=0).astype(np.float32))
    return np.concatenate(out, 1)
rng = np.random.default_rng(0); t0 = time.time(); Ft, Yt = [], []
for g in np.sort(rng.choice(sp['fit'], 600, replace=False)):
    x = np.asarray(X[g], dtype=np.float32); p = np.asarray(PM[g]).astype(np.float32); k = np.flatnonzero(p > 0.5); k = k[k >= 99][::3]
    Ft.append(feats(x)[k]); Yt.append(np.clip(np.asarray(Y[g])[k], -2, 2))
Ft = np.concatenate(Ft); Yt = np.concatenate(Yt); mu, sd = Ft.mean(0), Ft.std(0) + 1e-6; pca = PCA(48, random_state=0).fit(((Ft - mu) / sd)[::5]); Zt = pca.transform((Ft - mu) / sd)
print('train rows', Zt.shape, round(time.time() - t0), 's', flush=True)
Fv, Yv, Gv = [], [], []
for g in sp['v2'][::2]:
    x = np.asarray(VX[g], dtype=np.float32); m = np.asarray(VM[g]).copy(); m[:99] = False
    Fv.append(feats(x)[m]); Yv.append(np.clip(np.asarray(VY[g])[m], -2, 2)); Gv.append(np.asarray(G[g]).astype(np.float32)[m])
Fv = np.concatenate(Fv); Yv = np.concatenate(Yv); Gv = np.concatenate(Gv); Zv = pca.transform((Fv - mu) / sd)
def wc(y, p): w = np.abs(y); my = (w * y).sum() / w.sum(); mp = (w * p).sum() / w.sum(); return (w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum())
for k in (50, 200):
    kn = KNeighborsRegressor(n_neighbors=k, n_jobs=28).fit(Zt, Yt); P = kn.predict(Zv)
    s = np.mean([wc(Yv[:, t], P[:, t]) for t in (0, 1)]); gs = np.mean([wc(Yv[:, t], Gv[:, t]) for t in (0, 1)])
    bl = [np.mean([wc(Yv[:, t], (1 - a) * Gv[:, t] + a * P[:, t] * Gv[:, t].std() / P[:, t].std()) for t in (0, 1)]) for a in (0.1, 0.2)]
    print(f'kNN k={k}: da solo {s:.4f} | GRU {gs:.4f} | GRU+kNN 10% {bl[0]:.4f} 20% {bl[1]:.4f}  ({round(time.time() - t0)} s)', flush=True)
