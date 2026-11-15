"""Rows right after a reset of a5 (resp. a6): is a5 a deterministic monotone function of a0 of the same row (elapsed = dt of that row)?
Report: for each distinct a0 value, spread of a5; Spearman; monotonicity violations."""
import numpy as np, sys, pyarrow.parquet as pq, collections
from scipy.stats import spearmanr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); R = int(sys.argv[1]); NS = int(sys.argv[2])
for J in (5, 6):
    for lag in (1, 2):
        pairs = []
        for s in np.flatnonzero(rv == R)[:NS]:
            t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[104], FEATURE_COLUMNS[104 + J]]); a0 = t[FEATURE_COLUMNS[104]].to_numpy(); aj = t[FEATURE_COLUMNS[104 + J]].to_numpy()
            zr = np.flatnonzero(aj[:-lag] <= -5.199); 
            if lag == 1: ok = zr[aj[zr + 1] > -5.19]; pairs.append(np.c_[a0[ok + 1], aj[ok + 1]])
            else:
                ok = zr[(aj[zr + 1] > -5.19) & (aj[zr + 2] > -5.19)]; pairs.append(np.c_[a0[ok + 1], a0[ok + 2], aj[ok + 2]])
        X = np.concatenate(pairs)
        if lag == 1:
            g = collections.defaultdict(list)
            for a, b in X: g[a].append(b)
            spread = np.array([np.ptp(v) for v in g.values() if len(v) > 3]); ua = np.array(sorted(g)); med = np.array([np.median(g[a]) for a in ua])
            viol = np.mean(np.diff(med) < -1e-6)
            print(f'R{R} a{J} reset+1: n {len(X)}, distinct a0 {len(g)}, Spearman {spearmanr(X[:,0], X[:,1])[0]:.5f}, within-a0 spread of a{J}: median {np.median(spread):.2e} 99% {np.quantile(spread,.99):.2e}; monotone violations of medians {viol:.4f}')
            for a in ua[:6]: print(f'     a0 {a:.4f} -> a{J} values {np.unique(np.round(g[a], 4))[:6]} (n {len(g[a])})')
        else:
            print(f'R{R} a{J} reset+2: n {len(X)}, Spearman(a0 row1 + a0 row2 proxy?) skip')
