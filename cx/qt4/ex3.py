"""a7 counter: per regime, value -> integer count by rank of the sorted distinct values (pooled over NS seqs); transitions: +1 / reset to 0 / other.
Which events coincide with resets: i0/i1 price-block change, i0/i1 trade-block change, a0 atom; also 'stays' (same count)."""
import numpy as np, sys, pyarrow.parquet as pq, collections
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); NS = int(sys.argv[1])
cols = list(range(0, 52)) + list(range(52, 104)) + list(range(104, 112))
for r in range(4):
    seqs = np.flatnonzero(rv == r)[:NS]; data = []
    for s in seqs:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); data.append(np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols]))
    vals = np.unique(np.concatenate([d[:, 111] for d in data])); print(f'=== r{r}: {len(vals)} distinct a7 values')
    tr = collections.Counter(); evr = collections.Counter(); evs = collections.Counter(); nres = 0; ninc = 0
    for d in data:
        c = np.searchsorted(vals, d[:, 111]); dc = c[1:] - c[:-1]
        kind = np.where(c[1:] == 0, 'reset' if True else '', np.where(dc == 1, '+1', np.where(dc == 0, 'stay', 'other')))
        kind = np.where((c[1:] == 0) & (c[:-1] == 0), 'stay0', kind)
        tr.update(kind.tolist())
        ev = {}
        for nm, (a, b) in (('p0', (0, 22)), ('v0', (22, 44)), ('t0', (44, 52)), ('p1', (52, 74)), ('v1', (74, 96)), ('t1', (96, 104))):
            ev[nm] = (d[1:, a:b] != d[:-1, a:b]).any(1)
        key = np.array(['.'.join(nm for nm in ev if ev[nm][i]) for i in range(len(kind))])
        for k in ('reset', '+1', 'stay0', 'other', 'stay'):
            m = kind == k
            if m.any(): evs.update([(k, kk) for kk in key[m]])
    print('  transitions:', dict(tr))
    for k in ('reset', '+1', 'stay0', 'other'):
        tot = sum(v for (a, b), v in evs.items() if a == k)
        top = sorted([(v, b) for (a, b), v in evs.items() if a == k], reverse=True)[:8]
        print(f'  {k:6s} n={tot}: ' + ', '.join(f'{b or "none"} {v/tot:.3f}' for v, b in top))
