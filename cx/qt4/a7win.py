"""a7 = number of previous rows inside a trailing time window?  count c_t (rank of the a7 value per regime), T = cumsum(dt).
Bounds: span(c) = T_t - T_{t-c} <= W < T_t - T_{t-c-1} = span(c+1).  Variants: window measured from row t (dt_t included) or from row t-1."""
import numpy as np, sys, pyarrow.parquet as pq
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
R = int(sys.argv[1]); M = np.load(f'dt_map_r{R}.npz'); zk = M['z']; dtk = M['dt']; vals = np.load(f'ext_vals_r{R}.npz')['v7']
def dec(a0):
    i = np.clip(np.searchsorted(zk, a0), 0, len(zk) - 1); return np.where((zk[i] == a0) & np.isfinite(dtk[i]), dtk[i], np.inf)
LO = []; HI = []; LO2 = []; HI2 = []
for s in np.flatnonzero(rv == R)[:25]:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[104], FEATURE_COLUMNS[111]]); a0 = t[FEATURE_COLUMNS[104]].to_numpy(); a7 = t[FEATURE_COLUMNS[111]].to_numpy()
    dt = dec(a0); c = np.searchsorted(vals, a7); T = np.cumsum(np.where(np.isfinite(dt), dt, 1e12))
    idx = np.arange(len(T)); ok = (idx - c - 1 >= 0) & np.isfinite(dt)
    i = idx[ok]; cc = c[ok]
    LO.append(T[i] - T[i - cc]); HI.append(T[i] - T[i - cc - 1])                       # window ending at row t, previous rows
    j = i[i - cc - 2 >= 0]; cj = c[j]; LO2.append(T[j - 1] - T[j - 1 - cj]); HI2.append(T[j - 1] - T[j - 2 - cj])   # measured from row t-1
for nm, lo, hi in (('from row t', LO, HI), ('from row t-1', LO2, HI2)):
    lo = np.concatenate(lo); hi = np.concatenate(hi)
    print(f'R{R} {nm}: rows {len(lo)} | max lower bound {lo.max():.1f}  min upper bound {hi.min():.1f}  -> consistent: {lo.max() < hi.min()} | violations if W = median feasible: ', end='')
    W = np.median(np.r_[lo.max(), hi.min()]); print(f'{np.mean((lo > W) | (hi <= W)):.5f}; quantiles of lo {np.quantile(lo, [.5, .99, .999]).round(1)} hi {np.quantile(hi, [.001, .01, .5]).round(1)}')
