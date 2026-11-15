"""Atoms / plateaus of the trade block per regime and column: most frequent P values, and the empty gap around each (plateau of the quantile map)."""
import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
from multiprocessing import Pool
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
np.set_printoptions(linewidth=250, precision=4, suppress=True)
COLS = list(range(44, 52)) + list(range(96, 104)); NSQ = int(sys.argv[1]) if len(sys.argv) > 1 else 30
def load(s):
    pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in COLS])
    return np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in COLS]).astype(np.float32)
if __name__ == '__main__':
    rs = np.random.RandomState(1)
    for r in range(4):
        idx = np.sort(np.flatnonzero(rv == r)[rs.permutation((rv == r).sum())[:NSQ]])
        with Pool(3) as p: Z = np.concatenate(p.map(load, idx))
        np.save(f'/dev/null', 0) if False else None
        P = ndtr(Z.astype(np.float64)) * 99
        print(f'=== regime {r}: {len(idx)} seqs, {len(Z)} rows')
        for j, c in enumerate(COLS):
            v, cnt = np.unique(np.round(P[:, j], 4), return_counts=True); o = np.argsort(-cnt)[:8]; o = o[np.argsort(v[o])]
            desc = []
            for i in o:
                lo = v[i - 1] if i > 0 else np.nan; hi = v[i + 1] if i + 1 < len(v) else np.nan
                desc.append(f'{v[i]:.3f}({cnt[i] / len(Z):.3f})[{lo:.2f},{hi:.2f}]')
            print(f'  col {c} {FEATURE_COLUMNS[c]} uniq {len(v)}: ' + ' '.join(desc))
