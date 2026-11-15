"""Does sub-float16 (tail) precision carry static book information? Large tick, scored rows of valid.
GBM on the CURRENT ROW (+ 1-row diffs of i0 volumes) in float32 (parquet) vs float16 (our storage), sequence split (V1 fit -> V2 test).
Reports: direction AUC (t0>t1), metric of a GBM regressor alone, and stacked on the 8-member baseline (residual GBM)."""
import numpy as np, pyarrow.parquet as pq, sys, lightgbm as lgb
sys.path.insert(0, '/workspace/cx'); from plots.forensic_common import *
from common import splits
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import roc_auc_score
REGI = int(sys.argv[1]) if len(sys.argv) > 1 else 3
ids = np.flatnonzero(REG == REGI); B = base(); sp = splits(); v1 = set(sp['v1'].tolist())
def rd(g):
    p = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); t = p.read_row_group(int(g))
    x = np.column_stack([t.column(i).to_numpy() for i in range(4, 116)]).astype(np.float32)
    m = np.asarray(VM[g]).copy(); m[:99] = False; r = np.flatnonzero(m)
    x16 = x.astype(np.float16).astype(np.float32)
    def f(xx):
        d = np.diff(xx[:, 22:44], axis=0, prepend=xx[:1, 22:44])
        d10 = xx[:, 22:44] - np.r_[np.repeat(xx[:1, 22:44], 10, 0), xx[:-10, 22:44]]
        return np.c_[xx, d, d10][r]
    y = np.asarray(VY[g])[r]; pb = B[g][r].astype(np.float32)
    return f(x), f(x16), y, pb, np.full(len(r), g)
with ThreadPoolExecutor(16) as ex: out = list(ex.map(rd, ids))
F32, F16, Y, PB, S = [np.concatenate([o[k] for o in out]) for k in range(5)]
tr = np.array([s in v1 for s in S]); te = ~tr
print(f'regime {REGI}: seqs {len(ids)}, scored rows {len(Y)}, fit {tr.sum()} test {te.sum()}', flush=True)
Yc = np.clip(Y, -2, 2)
def run(F, tag):
    res = {}
    # direction classifier
    lab = (Yc[:, 0] > Yc[:, 1]).astype(int); w = np.abs(Yc).sum(1)
    prm = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=24)
    # inner split of fit seqs for early stopping
    fs = np.unique(S[tr]); inner = np.isin(S, fs[::5]) & tr; fit = tr & ~inner
    m = lgb.train(prm, lgb.Dataset(F[fit], lab[fit], weight=w[fit]), 2000, valid_sets=[lgb.Dataset(F[inner], lab[inner], weight=w[inner])], callbacks=[lgb.early_stopping(100, verbose=False)])
    res['dirAUC'] = roc_auc_score(lab[te], m.predict(F[te]), sample_weight=w[te])
    # regressors per target, alone and residual on baseline
    pr = np.zeros((te.sum(), 2)); ps = np.zeros((te.sum(), 2))
    for k in range(2):
        prm2 = dict(objective='l2', learning_rate=0.05, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=24)
        wk = np.abs(Yc[:, k])
        m = lgb.train(prm2, lgb.Dataset(F[fit], Yc[fit, k], weight=wk[fit]), 2000, valid_sets=[lgb.Dataset(F[inner], Yc[inner, k], weight=wk[inner])], callbacks=[lgb.early_stopping(100, verbose=False)])
        pr[:, k] = m.predict(F[te])
        Fs = np.c_[PB, F]; r = Yc[:, k] - PB[:, k]
        m = lgb.train(dict(prm2, learning_rate=0.02, num_leaves=15, min_data_in_leaf=2000), lgb.Dataset(Fs[fit], r[fit], weight=wk[fit]), 2000, valid_sets=[lgb.Dataset(Fs[inner], r[inner], weight=wk[inner])], callbacks=[lgb.early_stopping(100, verbose=False)])
        ps[:, k] = PB[te, k] + m.predict(Fs[te])
    res['gbm_alone'] = np.mean([wp(Yc[te, k], pr[:, k]) for k in range(2)])
    res['base'] = np.mean([wp(Yc[te, k], PB[te, k]) for k in range(2)])
    res['base+resid'] = np.mean([wp(Yc[te, k], ps[:, k]) for k in range(2)])
    print(tag, ' '.join(f'{a} {b:.4f}' for a, b in res.items()), flush=True)
run(F16, 'float16')
run(F32, 'float32')
