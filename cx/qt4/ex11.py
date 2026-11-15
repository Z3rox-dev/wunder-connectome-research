"""Side symmetry of a5: reset (a5 == min) vs exact traded volume X1 (ask side) / X2 (bid side) of i0 in the row (qt3 decode)."""
import numpy as np, sys, pyarrow.parquet as pq, collections
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
sys.path.insert(0, '/workspace/cx/qt3'); import decode_trade as DT
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
for R in range(4):
    C = collections.Counter()
    for s in np.flatnonzero(rv == R)[:12]:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in (48, 49, 50, 51, 109)]); Z = np.column_stack([t[n_].to_numpy() for n_ in t.column_names])
        w = DT.decode_dv(Z[:, :4], R, integer=True); X1 = w[:, 0]; X2 = w[:, 2]; reset = Z[:, 4] <= -5.199
        for a, b, r in zip(X1 > 0, X2 > 0, reset): C[(bool(a), bool(b), bool(r))] += 1
    out = []
    for a, b in ((True, False), (False, True), (True, True), (False, False)):
        n = C[(a, b, True)] + C[(a, b, False)]; out.append(f'ask-trade {int(a)} bid-trade {int(b)}: rows {n}, a5 reset {C[(a, b, True)] / max(n, 1):.4f}')
    print(f'R{R}: ' + ' | '.join(out), flush=True)
