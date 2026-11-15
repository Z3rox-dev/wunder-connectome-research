"""Premise check for 'fine queue information lost by float16': on large-tick V2 sequences, does order-flow information that only
float32 inputs resolve (small changes of the huge best queues, which sit in the saturated tail |z|>2 of the obfuscating transform)
add predictive power on top of the train-only LE8T ensemble?  Two IDENTICAL GBM pipelines (same features, same max_bin=4095),
one fed float32 values, one fed the float16-rounded values (= what our models are trained on).  Sequence-split cross-fit; metric = WP
on scored rows.  If fp32 >> fp16 the information exists; if both equal it does not (the earlier test used 255 bins: blind to it)."""
import sys, numpy as np, pyarrow.parquet as pq, multiprocessing as mp
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/wnn_connectome_starterpack')
from common import splits, wcorr_np
D = '/workspace/cx/data/'
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
SEEDS = (300, 400, 500, 600, 700, 800, 900, 1000)
VC = list(range(22, 44))          # i0 bid + ask volume-like columns


def feats(x, ev):
    T = len(x); z = x[:, VC]; out = [z]
    for k in (1, 8, 64):
        zp = np.vstack([np.repeat(z[:1], k, 0), z[:-k]]); out.append(z - zp)
    ch = np.vstack([np.zeros((1, len(VC)), bool), np.diff(z, axis=0) != 0]).astype(np.float32)
    c = np.cumsum(ch, 0); c64 = c - np.vstack([np.zeros((64, len(VC))), c[:-64]]); out.append(c64)
    last = np.maximum.accumulate(np.where(ev, np.arange(T), -10 ** 6)); out.append(np.minimum(np.arange(T) - last, 5000)[:, None].astype(np.float32))
    return np.concatenate(out, 1).astype(np.float32)


def work(i):
    sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
    t = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet').read_row_group(int(i), columns=FEATURE_COLUMNS, use_threads=False)
    x32 = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32); x16 = x32.astype(np.float16).astype(np.float32)
    m = np.load(D + 'valid_m.npy', mmap_mode='r')[i]; y = np.asarray(np.load(D + 'valid_y.npy', mmap_mode='r')[i]); ev = x32[:, 110] < -5
    k = np.flatnonzero(m); k = k[k >= 99]
    return i, feats(x32, ev)[k], feats(x16, ev)[k], k, y[k]


if __name__ == '__main__':
    import lightgbm as lgb
    v2 = np.array(splits()['v2']); ids = np.sort(v2[reg[v2] == 3])
    PA = None
    for s in SEEDS:
        v = np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'][ids].astype(np.float32); PA = v if PA is None else PA + v
    PA /= len(SEEDS)
    with mp.get_context('spawn').Pool(16) as pool: R = pool.map(work, ids)
    R = [(r[0], r[1], r[2], PA[j][r[3]], r[4]) for j, r in enumerate(R)]
    G = np.concatenate([np.full(len(r[3]), j) for j, r in enumerate(R)]); F32 = np.concatenate([r[1] for r in R]); F16 = np.concatenate([r[2] for r in R])
    P = np.concatenate([r[3] for r in R]); Y = np.concatenate([r[4] for r in R])
    print(f'large-tick V2 sequences {len(ids)}, scored rows {len(Y)}; rows whose 1-row volume change is visible in fp32 but not fp16: '
          f'{((F32[:, 22:44] != 0) & (F16[:, 22:44] == 0)).any(1).mean():.3f}', flush=True)
    fold = G % 2
    kw = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=400, subsample=0.7, subsample_freq=1, colsample_bytree=0.7, max_bin=4095, verbose=-1, n_jobs=16)
    for tgt in (0, 1):
        res = {}
        for nm, F in (('fp16', F16), ('fp32', F32), ('model-only', None)):
            out = np.zeros(len(Y))
            for f in (0, 1):
                tr, te = fold != f, fold == f
                Xtr = np.c_[P[tr], F[tr]] if F is not None else P[tr]; Xte = np.c_[P[te], F[te]] if F is not None else P[te]
                mdl = lgb.LGBMRegressor(**kw).fit(Xtr, Y[tr, tgt], sample_weight=np.abs(np.clip(Y[tr, tgt], -2, 2)) + 1e-3)
                out[te] = mdl.predict(Xte)
            res[nm] = out
        base = wcorr_np(Y[:, tgt], P[:, tgt])
        print(f't{tgt}: LE8T x8 WP {base:.4f} | GBM model-only {wcorr_np(Y[:, tgt], res["model-only"]):.4f} | GBM +fp16 flow {wcorr_np(Y[:, tgt], res["fp16"]):.4f} '
              f'| GBM +fp32 flow {wcorr_np(Y[:, tgt], res["fp32"]):.4f}  => fp32 - fp16 = {wcorr_np(Y[:, tgt], res["fp32"]) - wcorr_np(Y[:, tgt], res["fp16"]):+.4f}', flush=True)
