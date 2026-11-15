"""Extras: (1) global vs per-regime map: overlap of distinct z values across regimes; (2) reset events of a5/a6/a7 vs i0 price-block / trade-block changes; (3) a7 counter values."""
import numpy as np, sys, pyarrow.parquet as pq, collections
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
np.set_printoptions(linewidth=220, precision=5, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
NS = int(sys.argv[1]); ZMIN = -5.1993
cols = list(range(0, 22)) + list(range(44, 52)) + list(range(52, 74)) + list(range(96, 104)) + list(range(104, 112))
vals = {r: [set() for _ in range(8)] for r in range(4)}; a7c = {r: collections.Counter() for r in range(4)}
stat = collections.defaultdict(lambda: np.zeros(4))
for r in range(4):
    for s in np.flatnonzero(rv == r)[:NS]:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols])
        P0 = z[:, 0:22]; T0 = z[:, 22:30]; P1 = z[:, 30:52]; T1 = z[:, 52:60]; E = z[:, 60:68]
        for j in range(8): vals[r][j].update(np.unique(E[:, j]).tolist())
        pc0 = np.r_[False, (P0[1:] != P0[:-1]).any(1)]; pc1 = np.r_[False, (P1[1:] != P1[:-1]).any(1)]
        tc0 = np.r_[False, (T0[1:] != T0[:-1]).any(1)]; tc1 = np.r_[False, (T1[1:] != T1[:-1]).any(1)]
        rest0 = collections.Counter(map(tuple, T0[:, 4:8].round(4))).most_common(1)[0][0]; tr0 = ~(np.abs(T0[:, 4:8] - np.array(rest0)) < 1e-4).all(1)   # i0 dv off rest = trade on the row
        rest1 = collections.Counter(map(tuple, T1[:, 4:8].round(4))).most_common(1)[0][0]; tr1 = ~(np.abs(T1[:, 4:8] - np.array(rest1)) < 1e-4).all(1)
        for j, nm in ((5, 'a5'), (6, 'a6'), (7, 'a7')):
            zr = E[:, j] <= ZMIN + 1e-3
            for ev, en in ((pc0, 'pc0'), (tr0, 'tr0'), (pc1, 'pc1'), (tr1, 'tr1')):
                stat[(r, nm, en)] += [np.sum(zr & ev), np.sum(zr), np.sum(ev), len(ev)]
        a7c[r].update(np.round(E[:, 7], 4).tolist())
print('distinct z values per regime / shared with other regimes:')
for j in range(8):
    row = []
    for r in range(4):
        other = set().union(*[vals[q][j] for q in range(4) if q != r]); row.append(f'r{r} {len(vals[r][j]):6d}/{len(vals[r][j] & other):6d}')
    print(f'  a{j}: ' + ' | '.join(row))
print('zero-atom rows (z=-5.1993) vs events: P(event|zero), P(zero|event), base rates')
for k, v in sorted(stat.items()):
    print(f'  r{k[0]} {k[1]} vs {k[2]}: P(ev|zero) {v[0]/max(v[1],1):.3f}  P(zero|ev) {v[0]/max(v[2],1):.3f}  P(zero) {v[1]/v[3]:.3f} P(ev) {v[2]/v[3]:.3f}')
for r in range(4): print(f'a7 values r{r}:', sorted(a7c[r].items())[:45])
