"""Can sequences be ordered in calendar time? Per-sequence means of the extras a0..a7 and of i0/i1 volume levels (rows ::200),
train vs valid per tick regime: a feature whose valid values sit at one END of the train range is a candidate clock.
Prints, per regime and feature: train quantiles, valid median, share of train below the valid median, AUC train-vs-valid."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.metrics import roc_auc_score
TX, _ = load('train'); VX, _ = load('valid')
def stats(X):
    out = []
    for i in range(X.shape[0]):
        a = np.asarray(X[i, 99::200]).astype(np.float32)
        out.append(np.concatenate([a[:, 104:112].mean(0), a[:, 104:112].std(0), [a[:, 22:44].mean(), a[:, 74:96].mean(), a[:, 0:22].std(), a[:, 52:74].std()]]))
    return np.array(out)
St = stats(TX); Sv = stats(VX)
np.save(D + 'seqstats_train.npy', St); np.save(D + 'seqstats_valid.npy', Sv)
Ut = np.load(D + 'train_unit.npy'); Uv = np.load(D + 'valid_unit.npy')
names = [f'a{i}_mean' for i in range(8)] + [f'a{i}_std' for i in range(8)] + ['i0vol', 'i1vol', 'i0px_sd', 'i1px_sd']
for u in (0.125, 0.241, 0.469, 0.657):
    t = np.abs(Ut - u) < .01; v = np.abs(Uv - u) < .01
    print(f'== unit {u}: train {t.sum()} valid {v.sum()}')
    for j, n in enumerate(names):
        a, b = St[t, j], Sv[v, j]
        auc = roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])
        q = np.quantile(a, [.05, .5, .95])
        print(f'{n:9s} train q05/50/95 {q[0]:8.3f} {q[1]:8.3f} {q[2]:8.3f} | valid med {np.median(b):8.3f} | train<validmed {np.mean(a < np.median(b)):.2f} | AUC {auc:.3f}')
