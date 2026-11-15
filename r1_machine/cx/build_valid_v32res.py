"""Full-precision residual of the i0 volume columns for VALID from the local float32 valid.parquet (see fetch_vol32.py)."""
import sys, numpy as np, pyarrow.parquet as pq
sys.path.insert(0, '/workspace/cx'); from common import D
X = np.load(D + 'valid_x.npy', mmap_mode='r'); S, L, _ = X.shape
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); assert pf.metadata.num_row_groups == S
COLS = [f'i0_v{k}' for k in range(22)]; out = np.lib.format.open_memmap(D + 'valid_v32res.npy', mode='w+', dtype=np.float16, shape=(S, L, 22))
for g in range(S):
    t = pf.read_row_group(g, columns=COLS); v = np.stack([t.column(c).to_numpy() for c in COLS], 1).astype(np.float32)
    x16 = np.asarray(X[g, :, 22:44]).astype(np.float32)
    if g < 3 or g % 500 == 0: print(g, 'max|fp16(v)-x|', np.abs(v.astype(np.float16).astype(np.float32) - x16).max(), 'max|res|', np.abs(v - x16).max(), flush=True)
    out[g] = (v - x16).astype(np.float16)
out.flush(); print('DONE')
