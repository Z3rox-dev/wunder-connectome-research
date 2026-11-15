"""Period classifier for r3 as a function of the number of rows seen (99, 400, 1000, 3000): same summary statistics as the regime selector, logistic regression,
trained on fit vs V1, tested on hold and V2.  Features are saved for the simulation (/dev/shm/fx_period3_r3.npz).
usage: fx_period3.py"""
import numpy as np, sys, os
os.environ.setdefault('OMP_NUM_THREADS', '6')
sys.path.insert(0, '/workspace/cx')
from common import splits
D = '/workspace/cx/data/'; UN = np.array([.125, .241, .469, .657]); NS = (99, 400, 1000, 3000)
RT = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1); RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
def feats(f, idx):
    X = np.load(D + f, mmap_mode='r'); out = np.zeros((len(NS), len(idx), 448), np.float64)
    for a, s in enumerate(idx):
        xb = np.nan_to_num(np.asarray(X[s, :NS[-1]]).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0); dd = np.abs(xb[1:] - xb[:-1]); ch = dd > 1e-6
        for k, n in enumerate(NS):
            x = xb[:n]; m = x.mean(0); v = np.maximum((x * x).mean(0) - m * m, 0.0); out[k, a] = np.concatenate([m, np.sqrt(v), dd[:n - 1].sum(0) / (n - 1), ch[:n - 1].sum(0) / (n - 1)])
    return out
it = np.where(RT == 3)[0]; iv = np.where(RV == 3)[0]; FT = feats('train_x.npy', it); FV = feats('valid_x.npy', iv)
np.savez('/dev/shm/fx_period3_r3.npz', FT=FT, FV=FV, it=it, iv=iv, NS=np.array(NS))
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sp = splits(); fit = set(sp['fit'].tolist()); hold = set(sp['hold'].tolist()); v1 = set(sp['v1'].tolist()); v2 = set(sp['v2'].tolist())
a = np.array([i in fit for i in it]); h = np.array([i in hold for i in it]); b = np.array([i in v1 for i in iv]); c = np.array([i in v2 for i in iv])
for k, n in enumerate(NS):
    X = np.concatenate([FT[k][a], FV[k][b]]); y = np.concatenate([np.zeros(a.sum()), np.ones(b.sum())]); mu = X.mean(0); sd = X.std(0) + 1e-6
    Xt = np.concatenate([FT[k][h], FV[k][c]]); yt = np.concatenate([np.zeros(h.sum()), np.ones(c.sum())]); line = f'first {n:5d} rows:'
    for C_ in (0.01, 0.03, 0.1, 1.0):
        m = LogisticRegression(C=C_, class_weight='balanced', max_iter=5000).fit((X - mu) / sd, y); p = m.predict_proba((Xt - mu) / sd)[:, 1]
        line += f' | C={C_}: AUC {roc_auc_score(yt, p):.4f} hold->train {float((p[yt == 0] < .5).mean()):.3f} V2->valid {float((p[yt == 1] >= .5).mean()):.3f}'
    print(line, flush=True)
