"""Per i0 quote-change event (large tick): decoded direction d0, previous i0 directions, and the most recent i1 price-block change
(22-dim diff vector, its age in rows, number of i1 price changes in last 50/500 rows). Train subset + all valid."""
import numpy as np, sys
from multiprocessing import Pool
sys.path.insert(0, '/workspace/cx'); from common import D
DW = np.load('/workspace/cx/eda2/f4_prevedibilita/dir_w.npy')
def work(arg):
    split, i = arg
    X = np.load(D + f'{split}_x.npy', mmap_mode='r'); x = np.asarray(X[i], np.float32); T = len(x)
    e0 = np.flatnonzero(x[1:, 110] < -5) + 1
    d0 = np.sign(np.round(2 * (np.c_[x[e0, :22] - x[e0 - 1, :22], np.ones(len(e0))] @ DW[3, 1])))
    ch1 = np.r_[False, (np.abs(np.diff(x[:, 52:74], axis=0)) > 1e-6).any(1)]
    idx = np.arange(T); last1 = np.maximum.accumulate(np.where(ch1, idx, -1))
    c1 = np.cumsum(ch1)
    out = []
    for j, r in enumerate(e0):
        if r < 2000 or j < 3: continue
        l = last1[r - 1]                       # strictly before the i0 event row
        if l <= 0: f = np.zeros(22); age = 99999
        else: f = x[l, 52:74] - x[l - 1, 52:74]; age = r - l
        same = x[r, 52:74] - x[r - 1, 52:74] if ch1[r] else np.zeros(22)
        out.append(np.r_[i, r, d0[j], d0[j - 1], d0[j - 2], d0[j - 3], age, c1[r - 1] - c1[max(r - 51, 0)], c1[r - 1] - c1[max(r - 501, 0)], f, same])
    return np.array(out, np.float32)
if __name__ == '__main__':
    U = np.load(D + 'train_unit.npy'); UV = np.load(D + 'valid_unit.npy')
    bt = np.where(np.abs(U - 0.657) < 0.03)[0]; bt = np.sort(np.random.RandomState(1).choice(bt, 1500, replace=False))
    bv = np.where(np.abs(UV - 0.657) < 0.03)[0]
    with Pool(12) as p:
        rv = np.concatenate(p.map(work, [('valid', i) for i in bv], chunksize=4)); np.save('ev_valid.npy', rv); print('valid', rv.shape, flush=True)
        rt = np.concatenate(p.map(work, [('train', i) for i in bt], chunksize=4)); np.save('ev_train.npy', rt); print('train', rt.shape, flush=True)
