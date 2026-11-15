import numpy as np, sys, pyarrow.parquet as pq
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); R = int(sys.argv[1]); K = int(sys.argv[2]); T0 = int(sys.argv[3])
s = int(np.flatnonzero(rv == R)[K]); t = pf.read_row_group(s); d = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(112)])
vals = np.unique(d[:, 111]); c = np.searchsorted(vals, d[:, 111])
for i in range(T0, T0 + 70):
    ev = ''.join(nm if (d[i, a:b] != d[i - 1, a:b]).any() else '.' * len(nm) for nm, (a, b) in (('P', (0, 22)), ('V', (22, 44)), ('T', (44, 52)), ('p', (52, 74)), ('v', (74, 96)), ('t', (96, 104))))
    print(f'{i:5d} {ev}  a7 {c[i]:3d} ({d[i,111]: .4f})  a0 {d[i,104]: .4f} a1 {d[i,105]: .4f} a4 {d[i,108]: .4f} a5 {d[i,109]: .4f} a6 {d[i,110]: .4f}  i0dv {d[i,48:52].round(3)} i1dv {d[i,100:104].round(3)}')
