"""For every scored large-tick valid row (order of rows_big.npz): last i1 price-block change diff vector (22), its age, and the
i1 price-block deviation from its per-sequence-causal most common vector (approximated by the running mode = first-row vector)."""
import numpy as np, sys
from multiprocessing import Pool
sys.path.insert(0, '/workspace/cx'); from common import D
c = np.load('rows_big.npz'); seq = c['seqi']; row = c['row'].astype(int)
def work(s):
    X = np.load(D + 'valid_x.npy', mmap_mode='r'); x = np.asarray(X[s], np.float32)
    rr = row[seq == s]
    ch1 = np.r_[False, (np.abs(np.diff(x[:, 52:74], axis=0)) > 1e-6).any(1)]
    idx = np.arange(len(x)); last = np.maximum.accumulate(np.where(ch1, idx, 0))
    l = last[rr]; f = np.where((l > 0)[:, None], x[l, 52:74] - x[np.maximum(l - 1, 0), 52:74], 0)
    age = np.where(l > 0, rr - l, 99999)
    # net i1 activity in last 200 rows, and i0 quote changes in last 200 rows
    c1 = np.cumsum(ch1); n200 = c1[rr] - c1[np.maximum(rr - 200, 0)]
    return np.c_[f, age, n200].astype(np.float32)
if __name__ == '__main__':
    us = np.unique(seq)
    with Pool(12) as p: res = p.map(work, us, chunksize=4)
    out = np.empty((len(seq), 24), np.float32)
    for s, r in zip(us, res): out[seq == s] = r
    np.save('i1feat_big.npy', out); print(out.shape)
