"""Can the PERIOD (train period vs valid period) of a sequence be recognised from its own first rows?  Per regime, summary statistics of the first N rows of each sequence
(mean / std / min / max of the 112 features), gradient boosting, 5-fold cross-validated AUC and accuracy.  Uses only each sequence's own content.
usage: fx_period.py [NROWS=99]"""
import numpy as np, sys, time
N = int(sys.argv[1]) if len(sys.argv) > 1 else 99
D = '/workspace/cx/data/'; UN = np.array([.125, .241, .469, .657])
def feats(f, n):
    X = np.load(D + f, mmap_mode='r'); S = X.shape[0]; out = np.zeros((S, 4 * 112), np.float32)
    for s in range(S):
        a = np.asarray(X[s, :n]).astype(np.float32); out[s] = np.concatenate([a.mean(0), a.std(0), a.min(0), a.max(0)])
    return out
t0 = time.time(); FT = feats('train_x.npy', N); FV = feats('valid_x.npy', N); print('features', FT.shape, FV.shape, f'{time.time() - t0:.0f}s', flush=True)
RT = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1); RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
np.savez('/dev/shm/fx_period_feats_%d.npz' % N, FT=FT, FV=FV, RT=RT, RV=RV)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
for r in range(4):
    X = np.concatenate([FT[RT == r], FV[RV == r]]); y = np.concatenate([np.zeros((RT == r).sum()), np.ones((RV == r).sum())]); p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=15, class_weight='balanced', random_state=0).fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
    acc_t = float(((p < .5) & (y == 0)).sum() / (y == 0).sum()); acc_v = float(((p >= .5) & (y == 1)).sum() / (y == 1).sum())
    print(f'r{r}: train {int((y == 0).sum())} valid {int((y == 1).sum())} | first {N} rows | AUC {roc_auc_score(y, p):.4f} | train recognised {acc_t:.3f} valid recognised {acc_v:.3f}', flush=True)
