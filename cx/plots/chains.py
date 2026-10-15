"""Rebuild end->start links between sequences (train + valid) by matching the last row of one window to the first row of another."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from common import *
from sklearn.neighbors import NearestNeighbors
X, Y = load('train'); VX, VY = load('valid')
cols = list(range(0, 104)) + [106, 107]                 # book/trade blocks of both instruments + slow extras a2, a3
F = np.concatenate([np.asarray(X[:, 0, cols], dtype=np.float32), np.asarray(VX[:, 0, cols], dtype=np.float32)])
Lr = np.concatenate([np.asarray(X[:, -1, cols], dtype=np.float32), np.asarray(VX[:, -1, cols], dtype=np.float32)])
n_tr = X.shape[0]; src = np.r_[np.zeros(n_tr, int), np.ones(VX.shape[0], int)]
nn_ = NearestNeighbors(n_neighbors=2).fit(F); d, j = nn_.kneighbors(Lr)
print('distanza al primo vicino: quantili', np.quantile(d[:, 0], [0.01, 0.1, 0.3, 0.5, 0.7, 0.9]).round(3))
for thr in (0.5, 1.0, 2.0):
    ok = (d[:, 0] < thr) & (j[:, 0] != np.arange(len(Lr)))
    a = src[ok]; b = src[j[ok, 0]]
    print(f'soglia {thr}: link trovati {ok.sum()} | treno->treno {np.sum((a==0)&(b==0))}  treno->valid {np.sum((a==0)&(b==1))}  valid->treno {np.sum((a==1)&(b==0))}  valid->valid {np.sum((a==1)&(b==1))}')
    print(f'   finestre di training senza successore nel training: {n_tr - np.sum((a==0)&(b==0))} su {n_tr}; finestre di training senza predecessore: {n_tr - len(set(j[ok][(a==0)&(b==0), 0]))}')
