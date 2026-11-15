"""Collect distinct values (+counts) of the 8 extra columns per regime over all valid sequences (fp32) -> qt4/ext_vals_r{R}.npz (small)."""
import numpy as np, sys, pyarrow.parquet as pq, collections
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); J = [int(x) for x in sys.argv[1].split(',')]
C = {(r, j): collections.Counter() for r in range(4) for j in J}
for s in range(1873):
    t = pf.read_row_group(s, columns=[FEATURE_COLUMNS[104 + j] for j in J])
    for j in J:
        v, c = np.unique(t[FEATURE_COLUMNS[104 + j]].to_numpy(), return_counts=True); C[(rv[s], j)].update(dict(zip(v.tolist(), c.tolist())))
for r in range(4):
    out = {}
    for j in J:
        k = np.array(sorted(C[(r, j)])); out[f'v{j}'] = k.astype(np.float32); out[f'c{j}'] = np.array([C[(r, j)][x] for x in k.tolist()])
    np.savez(f'ext_vals_r{r}.npz', **out); print(r, {j: len(C[(r, j)]) for j in J}, flush=True)
