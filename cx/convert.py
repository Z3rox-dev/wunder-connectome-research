"""Convert parquet -> flat memmaps. Features float16 (train) to fit disk; targets float32."""
import sys, numpy as np, pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '/workspace/wnn_connectome_starterpack')
from utils import FEATURE_COLUMNS
D = '/workspace/wnn_connectome_starterpack/datasets/'; O = '/workspace/cx/data/'
L = 20000
def work(a):
    name, lo, hi, n = a
    pf = pq.ParquetFile(D + name + '.parquet')
    X = np.lib.format.open_memmap(O + name + '_x.npy', mode='r+')
    Y = np.lib.format.open_memmap(O + name + '_y.npy', mode='r+')
    M = np.lib.format.open_memmap(O + name + '_m.npy', mode='r+') if name == 'valid' else None
    S = np.lib.format.open_memmap(O + name + '_seq.npy', mode='r+')
    for g in range(lo, hi):
        t = pf.read_row_group(g, use_threads=False)
        X[g] = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(X.dtype)
        Y[g] = np.column_stack([t['t0'].to_numpy(), t['t1'].to_numpy()])
        S[g] = t['seq_ix'][0].as_py()
        assert (t['step_in_seq'].to_numpy() == np.arange(L)).all()
        if M is not None: M[g] = t['is_scored'].to_numpy(zero_copy_only=False)
    return hi
for name, dt in [('valid', np.float32), ('train', np.float16)]:
    n = pq.ParquetFile(D + name + '.parquet').num_row_groups
    np.lib.format.open_memmap(O + name + '_x.npy', mode='w+', dtype=dt, shape=(n, L, 112))
    np.lib.format.open_memmap(O + name + '_y.npy', mode='w+', dtype=np.float32, shape=(n, L, 2))
    np.lib.format.open_memmap(O + name + '_seq.npy', mode='w+', dtype=np.int64, shape=(n,))
    if name == 'valid': np.lib.format.open_memmap(O + name + '_m.npy', mode='w+', dtype=bool, shape=(n, L))
    W = 28; b = np.linspace(0, n, W * 4 + 1).astype(int)
    with ProcessPoolExecutor(W) as ex:
        for r in ex.map(work, [(name, b[i], b[i + 1], n) for i in range(W * 4)]): print(name, r, flush=True)
print('DONE')
