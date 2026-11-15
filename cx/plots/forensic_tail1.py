"""Tail structure of volume columns in float32 parquet (large tick)."""
import numpy as np, pyarrow.parquet as pq, sys
sys.path.insert(0,'/workspace/cx'); from plots.forensic_common import *
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
ids = np.flatnonzero(REG == 3)[:3]
np.set_printoptions(linewidth=250, precision=6, suppress=True)
for g in ids:
    t = pf.read_row_group(int(g)); x = np.column_stack([t.column(i).to_numpy() for i in range(4, 116)]).astype(np.float64)
    for c in [22, 26, 30, 33, 40, 74]:
        v = x[:, c]; hi = v > 2.2
        print(g, c, 'frac>2.2 %.3f' % hi.mean(), 'uniq>2.2', len(np.unique(v[hi])), 'max %.6f' % v.max(), 'q', np.quantile(v, [.5, .9, .99, .999]))
        if hi.sum() > 20:
            u = np.sort(np.unique(v[hi])); print('   top values', u[-8:], ' gaps median %.2e' % np.median(np.diff(u)))
