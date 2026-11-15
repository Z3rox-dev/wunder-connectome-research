"""Period classifier with the package's own summary features of the first 99 rows (mean, std, mean |row difference|, change rate; rows rounded to fp16 as in the local arrays),
LINEAR (logistic regression per regime, deployable as one dot product).  Honest estimate: trained on fit (train period) vs V1 (valid period), tested on hold and V2.
usage: fx_period2.py"""
import numpy as np, sys, time, os
os.environ.setdefault('OMP_NUM_THREADS', '4')
sys.path.insert(0, '/workspace/cx')
from common import splits
D = '/workspace/cx/data/'; UN = np.array([.125, .241, .469, .657]); W = 99
def feats(f):
    X = np.load(D + f, mmap_mode='r'); S = X.shape[0]; out = np.zeros((S, 4 * 112), np.float64)
    for s in range(S):
        xb = np.nan_to_num(np.asarray(X[s, :W]).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0); m = xb.mean(0); v = np.maximum((xb * xb).mean(0) - m * m, 0.0)
        dd = np.abs(xb[1:] - xb[:-1]); out[s] = np.concatenate([m, np.sqrt(v), dd.sum(0) / (W - 1), (dd > 1e-6).sum(0) / (W - 1)])
    return out
FT = feats('train_x.npy'); FV = feats('valid_x.npy')
RT = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1); RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
sp = splits(); fit = np.sort(sp['fit']); hold = np.sort(sp['hold']); v1 = np.sort(sp['v1']); v2 = np.sort(sp['v2'])
np.savez('/dev/shm/fx_period2_feats.npz', FT=FT, FV=FV, RT=RT, RV=RV)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
for r in range(4):
    a = fit[RT[fit] == r]; b = v1[RV[v1] == r]; h = hold[RT[hold] == r]; c = v2[RV[v2] == r]
    X = np.concatenate([FT[a], FV[b]]); y = np.concatenate([np.zeros(len(a)), np.ones(len(b))]); mu = X.mean(0); sd = X.std(0) + 1e-6
    Xt = np.concatenate([FT[h], FV[c]]); yt = np.concatenate([np.zeros(len(h)), np.ones(len(c))])
    line = f'r{r}: fit {len(a)} V1 {len(b)} -> hold {len(h)} V2 {len(c)} |'
    for C_ in (0.03, 0.3, 3.0):
        m = LogisticRegression(C=C_, class_weight='balanced', max_iter=3000).fit((X - mu) / sd, y); p = m.predict_proba((Xt - mu) / sd)[:, 1]
        line += f' LR C={C_}: AUC {roc_auc_score(yt, p):.4f} hold->train {float((p[yt == 0] < .5).mean()):.3f} V2->valid {float((p[yt == 1] >= .5).mean()):.3f} |'
    g = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=15, class_weight='balanced', random_state=0).fit(X, y); p = g.predict_proba(Xt)[:, 1]
    line += f' GBM: AUC {roc_auc_score(yt, p):.4f} hold->train {float((p[yt == 0] < .5).mean()):.3f} V2->valid {float((p[yt == 1] >= .5).mean()):.3f}'
    print(line, flush=True)
