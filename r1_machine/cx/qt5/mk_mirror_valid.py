"""Mirror 25 valid sequences per regime (fp32 parquet -> exact decode -> bid/ask swap -> re-encode) and save them as float16 next to their indices.  Tables for the empirical inverse come from 40 other sequences."""
import numpy as np, sys, pyarrow.parquet as pq, time
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS; from mirror import Mirror
OUT = sys.argv[1]; NSEQ = int(sys.argv[2]); M = Mirror(); U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
rd = lambda s: np.column_stack([pf.read_row_group(int(s), columns=FEATURE_COLUMNS)[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float64); idx = []; XM = []; t0 = time.time()
for R in range(4):
    sq = np.flatnonzero(rv == R); M.set_obs(np.concatenate([rd(s) for s in sq[60:100]]), R)
    for s in sq[:NSEQ]:
        x = rd(s); y = M.mirror(x, R); y = np.where(np.isfinite(y), y, x); idx.append(s); XM.append(y.astype(np.float16))
    print(f'r{R} done {time.time() - t0:.0f}s', flush=True)
np.savez(OUT, idx=np.array(idx), x=np.stack(XM)); print('saved', OUT, np.stack(XM).shape)
