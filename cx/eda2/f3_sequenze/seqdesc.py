"""Phase 3 EDA: one pass over ALL sequences (train + valid), interpretable per-sequence descriptors + 100-row window sums of the
price-block changes (for i0~i1 coupling by CCA). Saves eda2/f3_sequenze/desc.npz and win.npz."""
import numpy as np, sys, os
from multiprocessing import Pool
D = '/workspace/cx/data/'; OUT = '/workspace/cx/eda2/f3_sequenze/'
L = 20000; W = 100
NAMES = []
def per_seq(args):
    split, i = args
    X = np.load(D + f'{split}_x.npy', mmap_mode='r'); Y = np.load(D + f'{split}_y.npy', mmap_mode='r')
    x = np.asarray(X[i], np.float32); y = np.asarray(Y[i], np.float32)
    d = np.diff(x, axis=0); nz = d != 0
    i0any = nz[:, :52].any(1); i0px = nz[:, :22].any(1); i0vol = nz[:, 22:44].any(1) & ~i0px; i0tr = nz[:, 44:52].any(1)
    i1any = nz[:, 52:104].any(1); i1px = nz[:, 52:74].any(1); i1tr = nz[:, 96:104].any(1)
    a6 = x[1:, 110] < -5
    f = {}
    for k, v in dict(i0any=i0any, i0px=i0px, i0vol=i0vol, i0tr=i0tr, a6=a6, i1any=i1any, i1px=i1px, i1tr=i1tr).items(): f['r_' + k] = v[98:].mean()
    # book "complexity": distinct price-change vectors
    for nm, a, b in (('i0', 0, 22), ('i1', 52, 74)):
        dd = np.round(d[nz[:, a:b].any(1), a:b], 2)
        f[f'nvec_{nm}'] = len(np.unique(dd, axis=0)) if len(dd) else 0
        f[f'pxstep_{nm}'] = np.median(np.abs(dd).sum(1)) if len(dd) else 0     # typical L1 size of a price-block change
    xs = x[99:]
    for j in range(8): f[f'a{j}_mean'] = xs[:, 104 + j].mean(); f[f'a{j}_std'] = xs[:, 104 + j].std()
    f['i0vol_lvl'] = xs[:, 22:44].mean(); f['i1vol_lvl'] = xs[:, 74:96].mean(); f['i0vol_sd'] = xs[:, 22:44].std(0).mean(); f['i1vol_sd'] = xs[:, 74:96].std(0).mean()
    f['i0px_sd'] = xs[:, 0:22].std(0).mean(); f['i1px_sd'] = xs[:, 52:74].std(0).mean()
    f['i0tr_sd'] = xs[:, 44:52].std(0).mean(); f['i1tr_sd'] = xs[:, 96:104].std(0).mean()
    # labels
    ys = np.clip(y[99:], -2, 2); f['absy'] = np.abs(ys).mean(); f['sdy0'] = ys[:, 0].std(); f['sdy1'] = ys[:, 1].std()
    ych = (np.diff(y[99:], axis=0) != 0).any(1); f['r_ych'] = ych.mean(); f['ych_per_a6'] = ych.mean() / max(a6[98:].mean(), 1e-6)
    # stationarity / burstiness (a6 = i0 top quote change)
    blk = a6[99:19899].reshape(10, -1).mean(1); f['a6_cv10'] = blk.std() / max(blk.mean(), 1e-6)
    ab = np.abs(ys[:19900]).reshape(10, -1).mean(1); f['absy_cv10'] = ab.std() / max(ab.mean(), 1e-6)
    cnt = a6[:19900].reshape(-1, 100).sum(1); f['a6_fano100'] = cnt.var() / max(cnt.mean(), 1e-6)
    ev = np.flatnonzero(a6); gaps = np.diff(ev) if len(ev) > 1 else np.array([L])
    f['a6_maxgap'] = gaps.max(); f['a6_gap_p90'] = np.quantile(gaps, .9)
    age = np.zeros(L - 1); last = -10 ** 6
    # share of rows more than 200 rows after the last a6 event
    idx = np.maximum.accumulate(np.where(a6, np.arange(L - 1), -10 ** 6)); age = np.arange(L - 1) - idx; f['quiet200'] = (age[98:] > 200).mean()
    # i0 <-> i1 timing coupling: lift of i1 price change at lag k relative to an i0 top-quote change
    base = i1px[98:].mean()
    for k in (-20, -5, -1, 0, 1, 5, 20):
        if k >= 0: a, b = a6[98:L - 1 - k], i1px[98 + k:]
        else: a, b = a6[98 - k:], i1px[98:L - 1 + k]
        f[f'lift_i1_k{k}'] = b[a].mean() / max(base, 1e-6) if a.any() else np.nan
    base0 = a6[98:].mean()
    for k in (1, 5):   # i0 top-quote change k rows AFTER an i1 price change
        a, b = i1px[98:L - 1 - k], a6[98 + k:]; f[f'lift_i0_after_i1_k{k}'] = b[a].mean() / max(base0, 1e-6) if a.any() else np.nan
    # window sums of price-block changes (100 rows) for CCA
    dw = d[98:98 + 199 * W]; win = np.concatenate([dw[:, 0:22].reshape(199, W, 22).sum(1), dw[:, 52:74].reshape(199, W, 22).sum(1)], 1)
    return np.array(list(f.values()), np.float32), list(f.keys()), win.astype(np.float16)

if __name__ == '__main__':
    jobs = [('train', i) for i in range(10607)] + [('valid', i) for i in range(1873)]
    with Pool(24) as p:
        res = p.map(per_seq, jobs, chunksize=8)
    F = np.stack([r[0] for r in res]); names = res[0][1]; Wn = np.stack([r[2] for r in res])
    np.savez(OUT + 'desc.npz', F=F, names=np.array(names), split=np.array([0] * 10607 + [1] * 1873))
    np.save(OUT + 'win.npy', Wn); print(F.shape, Wn.shape)
