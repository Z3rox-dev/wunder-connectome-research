"""Sequence-level constants / near-constants per column (identity leaks?), and per-sequence column means as instrument fingerprints:
do sequence-mean features predict the sequence's mean label (drift) or its metric weight beyond regime?"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from plots.forensic_common import *
V = np.load(D + 'valid_x.npy', mmap_mode='r')
ids = np.arange(0, 1873, 4)
const = np.zeros(112); vals = {}
mu = []; 
for g in ids:
    x = np.asarray(V[g, :2000]).astype(np.float32)
    sd = x.std(0); c = sd == 0; const += c
    mu.append(np.r_[x.mean(0), sd])
print('fraction of sequences where column is constant over first 2000 rows (cols with >1%):')
print([(c, round(const[c] / len(ids), 3)) for c in range(112) if const[c] / len(ids) > 0.01])
# do the first-2000-row summaries predict the sequence's mean signed label (drift) on rows >= 2000 within regime? (sequence-split ridge)
mu = np.array(mu); Y = np.asarray(VY[ids, 2000:]).astype(np.float32); M = np.asarray(VM[ids, 2000:])
dr = np.array([(np.clip(Y[i, M[i], 0], -2, 2) - np.clip(Y[i, M[i], 1], -2, 2)).mean() if M[i].any() else 0 for i in range(len(ids))])
reg = REG[ids]
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict
for g in range(4):
    s = reg == g; Xg = (mu[s] - mu[s].mean(0)) / (mu[s].std(0) + 1e-6)
    p = cross_val_predict(RidgeCV(alphas=np.logspace(0, 4, 9)), Xg, dr[s], cv=5)
    print(f'regime {g}: n {s.sum()}, drift sd {dr[s].std():.3f}, CV corr(first-2000 summary -> later drift) {np.corrcoef(p, dr[s])[0, 1]:+.3f}')
