"""Premise check: do large-tick i0 queue sizes live in a saturated tail of the obfuscating per-column transform, where fp16 storage
(and coarse decoders) lose resolution? Per i0/i1 volume column: share of rows with |z| > 2 by regime, distinct float32 vs float16
values in that tail, and the size of the fp32 movements that fp16 hides there."""
import sys, numpy as np, pyarrow.parquet as pq
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/wnn_connectome_starterpack')
from utils import FEATURE_COLUMNS
from common import splits
U = np.load('/workspace/cx/data/valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
v2 = np.array(splits()['v2']); rs = np.random.RandomState(0)
np.set_printoptions(precision=3, suppress=True, linewidth=220)
for g in (3, 0, 2):
    ids = rs.permutation(v2[reg[v2] == g])[:12]
    X = np.concatenate([np.column_stack([c.to_numpy() for c in pf.read_row_group(int(i), columns=FEATURE_COLUMNS).columns]).astype(np.float32) for i in ids])
    print(f'=== regime {g}: {len(ids)} V2 sequences, {len(X)} rows')
    for nm, a, b in (('i0 bid vol', 22, 33), ('i0 ask vol', 33, 44), ('i1 bid vol', 74, 85), ('i1 ask vol', 85, 96)):
        z = X[:, a:b]; tail = np.abs(z) > 2.0
        d32 = [len(np.unique(z[tail[:, j], j])) for j in range(b - a)]; d16 = [len(np.unique(z[tail[:, j], j].astype(np.float16))) for j in range(b - a)]
        print(f'  {nm}: share |z|>2 per column', np.round(tail.mean(0), 2))
        print(f'      distinct fp32 / fp16 values in tail ', [f'{p}/{q}' for p, q in zip(d32, d16)])
        print(f'      column max', np.round(z.max(0), 4), ' min', np.round(z.min(0), 4))
