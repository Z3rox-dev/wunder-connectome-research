import numpy as np, sys, pyarrow.parquet as pq
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
R = int(sys.argv[1]); M = np.load(f'dt_map_r{R}.npz'); zk = M['z']; dtk = M['dt']; res = M['resolved']; vals = np.load(f'ext_vals_r{R}.npz')['v7']
def dec(a0):
    i = np.clip(np.searchsorted(zk, a0), 0, len(zk) - 1); h = zk[i] == a0; return np.where(h & np.isfinite(dtk[i]), np.round(dtk[i]), np.inf), h & res[i]
S = []
for s in np.flatnonzero(rv == R)[:25]:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[104], FEATURE_COLUMNS[111]]); a0 = t[FEATURE_COLUMNS[104]].to_numpy(); a7 = t[FEATURE_COLUMNS[111]].to_numpy()
    dt, ex = dec(a0); c = np.searchsorted(vals, a7); T = np.cumsum(np.where(np.isfinite(dt), dt, 1e12)); S.append((T, c, ex))
for strict in (True, False):
    for W in (995, 998, 999, 1000, 1001, 1002, 1005, 1010):
        hit = tot = 0
        for T, c, ex in S:
            lo = np.searchsorted(T, T - W, side='right' if strict else 'left'); pred = np.arange(len(T)) - lo     # rows s<t with T_t - T_s < W (strict) or <= W
            m = np.arange(len(T)) > 60; hit += (pred[m] == c[m]).sum(); tot += m.sum()
        print(f'R{R} {"T_t-T_s <  W" if strict else "T_t-T_s <= W"}  W={W}: exact count match {hit / tot:.5f}')
