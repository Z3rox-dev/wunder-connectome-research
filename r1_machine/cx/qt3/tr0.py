"""Anatomy of the trade block (cols 44-51 i0, 96-103 i1) in fp32."""
import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); np.set_printoptions(linewidth=250, precision=4, suppress=True)
C0 = int(sys.argv[1]) if len(sys.argv) > 1 else 44; NSQ = int(sys.argv[2]) if len(sys.argv) > 2 else 2
print('names', [FEATURE_COLUMNS[c] for c in range(C0, C0 + 8)])
for r in range(4):
    for s in np.flatnonzero(rv == r)[:NSQ]:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(C0, C0 + 8)]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(C0, C0 + 8)]).astype(np.float64)
        P = ndtr(z) * 99; d = P[1:] - P[:-1]; ch = (d != 0); ev = ch.any(1)
        print(f'r{r} seq {s}: rows with change {ev.mean():.3f} | cols changed per event: mean {ch[ev].sum(1).mean():.1f} hist {np.bincount(ch[ev].sum(1), minlength=9)} | unique values per col {[len(np.unique(z[:, j])) for j in range(8)]}')
        # most frequent full state (rest state?)
        zr = z.round(6); us, cnt = np.unique(zr, axis=0, return_counts=True); o = np.argsort(-cnt)
        print('   distinct states', len(us), '| top state share', (cnt[o[0]] / len(z)).round(3), 'top5 shares', (cnt[o[:5]] / len(z)).round(3))
        print('   top state z', us[o[0]]); print('   top state P', ndtr(us[o[0]]) * 99)
        if len(o) > 1: print('   2nd state z', us[o[1]])
        print('   z min', z.min(0), '\n   z max', z.max(0))
        # per-column mode share
        ms = []
        for j in range(8):
            u_, c_ = np.unique(zr[:, j], return_counts=True); ms.append((u_[c_.argmax()], c_.max() / len(z)))
        print('   per-col mode z', np.array([m[0] for m in ms]), 'share', np.array([m[1] for m in ms]).round(3))
        # return to rest: after a non-rest row, is next row rest?
        rest = (zr == us[o[0]]).all(1); nr = np.flatnonzero(~rest[:-1]); print('   non-rest rows', (~rest).mean().round(3), '| next row is rest after a non-rest row:', rest[nr + 1].mean().round(3) if len(nr) else None)
