"""Price block: sign patterns of events per side, share of 'uniform shift' candidates, in-bin statistics. usage: px1.py NSEQ"""
import numpy as np, sys, pyarrow.parquet as pq, collections
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); np.set_printoptions(linewidth=250, precision=4, suppress=True)
NS = int(sys.argv[1]); SIDES = ((0, 11), (11, 22), (52, 63), (63, 74)); cols = [c for a, b in SIDES for c in range(a, b)]
for r in range(4):
    cnt = [collections.Counter() for _ in SIDES]; tot = [0] * 4; inb = [0] * 4; base = [collections.Counter() for _ in SIDES]
    for s in np.flatnonzero(rv == r)[:NS]:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols]).astype(np.float64)
        for k in range(4):
            zz = z[:, k * 11:(k + 1) * 11]; P = ndtr(zz) * 99; d = P[1:] - P[:-1]; ev = (d != 0).any(1); sg = np.sign(d[ev]).astype(np.int8); tot[k] += ev.sum()
            inb[k] += ((np.floor(P[1:]) == np.floor(P[:-1])).all(1) & ev).sum()
            for row in sg: cnt[k][row.tobytes()] += 1
            u, c = np.unique(zz.round(4), axis=0, return_counts=True); base[k][u[c.argmax()].tobytes()] += 1
    for k in range(4):
        mc = cnt[k].most_common(6); print(f'r{r} side {SIDES[k]}: events {tot[k]}, fully in-bin {inb[k] / max(tot[k], 1):.3f}, distinct sign patterns {len(cnt[k])}; top patterns:')
        for b, c in mc: print('     ', np.frombuffer(b, np.int8), round(c / tot[k], 3))
        bb, bc = base[k].most_common(1)[0]; print('   most frequent state (in', bc, 'of', NS, 'seqs):', np.frombuffer(bb, np.float64))
