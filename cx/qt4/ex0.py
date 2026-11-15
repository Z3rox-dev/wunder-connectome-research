"""Extras a0-a7 (cols 104-111) in fp32: discreteness, range, p = Phi(z)*99, per regime; rows with price-block / trade-block changes."""
import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
np.set_printoptions(linewidth=220, precision=4, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
print([FEATURE_COLUMNS[c] for c in range(104, 112)])
for r in range(4):
    for s in np.flatnonzero(rv == r)[:2]:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(112)]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(112)]).astype(np.float64)
        E = z[:, 104:]; P = ndtr(E) * 99
        pc = np.r_[False, (z[1:, :22] != z[:-1, :22]).any(1)]; tc = np.r_[False, (z[1:, 44:52] != z[:-1, 44:52]).any(1)]
        print(f'== r{r} seq {s}: price-block change rows {pc.mean():.3f}, i0 trade-block change rows {tc.mean():.3f}')
        for j in range(8):
            e = E[:, j]; d = np.r_[np.nan, np.diff(e)]
            print(f'  a{j}: nuniq {len(np.unique(e)):6d}  min {e.min():.4f} max {e.max():.4f}  P-range [{P[:,j].min():.3f},{P[:,j].max():.3f}]  frac changed {np.mean(d[1:]!=0):.3f}  changed|pc {np.mean(d[pc]!=0):.3f} changed|~pc {np.mean(d[~pc][1:]!=0):.3f}')
        print('  first 12 rows extras:\n', E[:12])
