"""Information horizon: direction AUC in wait cells when the classifier also sees the best-queue state k rows in the FUTURE (oracle)."""
import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from ev import *
exec(open(OUT + 'groups.py').read())
F = np.load(OUT + 'fut.npy'); K = [5, 10, 20, 50, 100]
pc = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=2000, lambda_l2=10, verbose=-1, num_threads=4)
nz = d != 0; h = 1; f, e = nz & (HALFV != h), nz & (HALFV == h); t = TON[e]
for nm, Z in [('now (queues)', GR['queues'])] + [(f'future +{k}', np.c_[GR['queues'], F[:, 3 * i:3 * i + 3]]) for i, k in enumerate(K)]:
    X = np.c_[pm, P, la, Z]; b = lgb.train(pc, lgb.Dataset(X[f], (d[f] > 0).astype(float), weight=w[f]), 200); pr = b.predict(X[e])
    s = f'{nm:14s}'
    for (lo, hi), n in zip(CELLS, CN): c = (t >= lo) & (t < hi); s += f' {n} {roc_auc_score(d[e][c] > 0, pr[c], sample_weight=w[e][c]):.4f}'
    print(s, flush=True)
