"""Hidden information below float16 precision in ANY column?  GBM residual stacker (sequence split, heavy regularisation) on the model
output + float32-minus-float16 residuals of all 112 columns (scaled by 1e4) + their 1-row changes. Control: same features shuffled across rows."""
import sys, numpy as np, pyarrow.parquet as pq, lightgbm as lgb
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); X16 = np.load(D + 'valid_x.npy', mmap_mode='r'); sp = splits()
P = np.load('/dev/shm/q_ENS_T12H3b.npz')['v']
rs = np.random.RandomState(0); ids = np.sort(rs.choice(1873, 360, replace=False))
def read(g):
    pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); t = pf.read_row_group(int(g)).to_pandas()
    cols = [c for c in t.columns if c not in ('seq_ix', 'step_in_seq', 'need_prediction', 'is_scored', 't0', 't1')]
    return t[cols].to_numpy(np.float32)
with ThreadPoolExecutor(16) as ex: X32 = list(ex.map(read, ids))
F, Y_, W_, P_, S_ = [], [], [], [], []
for j, g in enumerate(ids):
    m = np.asarray(VM[g], np.float32) * (np.arange(L) >= 99); r = np.flatnonzero(m > 0.05)
    res = (X32[j] - np.asarray(X16[g], np.float32)) * 1e4; dres = np.diff(res, axis=0, prepend=res[:1])
    F.append(np.c_[res[r], dres[r]]); Y_.append(np.clip(np.asarray(VY[g], np.float32)[r], -2, 2)); W_.append(m[r]); P_.append(np.clip(P[g][r].astype(np.float32), -2, 2)); S_.append(np.full(len(r), g))
F, Y_, W_, P_, S_ = map(np.concatenate, (F, Y_, W_, P_, S_)); inA = np.isin(S_, ids[::2]); inB = ~inA
print('rows', len(Y_), 'features', F.shape[1])
def wp1(yy, pp, ww):
    my, mp = (ww * yy).sum() / ww.sum(), (ww * pp).sum() / ww.sum(); return (ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum())
def gbm_gain(Z, tag):
    res = []
    for t in range(2):
        y = Y_[:, t]; w = np.abs(y) * W_; r = y - P_[:, t]; A_ids = np.unique(S_[inA]); fitA = np.isin(S_, A_ids[::2]); valA = inA & ~fitA
        Xf = np.c_[P_, Z]
        m = lgb.train(dict(objective='l2', learning_rate=0.03, num_leaves=15, min_data_in_leaf=2000, feature_fraction=0.8, lambda_l2=10, verbose=-1), lgb.Dataset(Xf[fitA], r[fitA], weight=w[fitA]), 600, valid_sets=[lgb.Dataset(Xf[valA], r[valA], weight=w[valA])], callbacks=[lgb.early_stopping(50, verbose=False)])
        gA = m.predict(Xf[valA]); gB = m.predict(Xf[inB]); best_a = max((wp1(y[valA], P_[valA, t] + a * gA, w[valA]), a) for a in (0, .25, .5, 1.0))[1]
        res.append((wp1(y[inB], P_[inB, t] + best_a * gB, w[inB]) - wp1(y[inB], P_[inB, t], w[inB]), m.best_iteration))
    print(f'{tag:34s}: t0 {res[0][0]:+.5f} (it {res[0][1]}) | t1 {res[1][0]:+.5f} (it {res[1][1]}) | mean {np.mean([q[0] for q in res]):+.5f}', flush=True)
gbm_gain(np.zeros((len(Y_), 0)), 'model output only')
gbm_gain(F, '+ float32 residuals of all 112 cols')
gbm_gain(F[rs.permutation(len(F))], '+ same, shuffled (control)')
