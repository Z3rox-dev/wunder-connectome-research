"""Are sequences of different regimes the same time windows seen from the other instrument?  Fingerprint = a7 counts (rows within ~1 ms, integer, instrument-independent) of rows 0..511,
mapped from z to the integer count with each regime's sorted distinct valid values (nearest value, works for fp16).  Collisions across / within regimes, and for colliding pairs the
event-type check: rows where i0 changed in one == rows where i1 changed in the other."""
import numpy as np, collections
UN = np.array([.125, .241, .469, .657]); NR = 512
V7 = [np.load(f'/workspace/cx/qt4/ext_vals_r{r}.npz')['v7'].astype(np.float64) for r in range(4)]
def counts(z, r):
    v = V7[r]; i = np.clip(np.searchsorted(v, z), 1, len(v) - 1); j = np.where(np.abs(z - v[i - 1]) <= np.abs(z - v[i]), i - 1, i); return j
H = collections.defaultdict(list); info = {}
for nm in ('train', 'valid'):
    X = np.load(f'/workspace/cx/data/{nm}_x.npy', mmap_mode='r'); un = np.load(f'/workspace/cx/data/{nm}_unit.npy'); rg = np.argmin(np.abs(un[:, None] - UN[None]), 1)
    for s in range(X.shape[0]):
        x = np.asarray(X[s, :NR], np.float64); c = counts(x[:, 111], rg[s]); key = c.tobytes()
        ev0 = (x[1:, :52] != x[:-1, :52]).any(1); ev1 = (x[1:, 52:104] != x[:-1, 52:104]).any(1)
        H[key].append((nm, s, int(rg[s]))); info[(nm, s)] = (ev0, ev1, c)
    print(nm, 'done', X.shape[0], flush=True)
groups = [v for v in H.values() if len(v) > 1]; pair = collections.Counter()
for g in groups:
    for i in range(len(g)):
        for j in range(i + 1, len(g)): pair[tuple(sorted((g[i][2], g[j][2])))] += 1
print(f'sequences {sum(len(v) for v in H.values())}, distinct fingerprints {len(H)}, colliding groups {len(groups)}, group sizes {collections.Counter(len(g) for g in groups)}')
print('collisions by regime pair (r_a, r_b):', dict(pair))
nz = [len(np.unique(info[k][2])) for k in list(info)[:200]]; print('fingerprint informativeness: distinct count values in the first 512 rows (median over 200 seqs):', np.median(nz))
chk = collections.Counter()
for g in groups[:400]:
    for i in range(len(g)):
        for j in range(i + 1, len(g)):
            a = info[(g[i][0], g[i][1])]; b = info[(g[j][0], g[j][1])]
            swapped = np.mean((a[0] == b[1]) & (a[1] == b[0])); same = np.mean((a[0] == b[0]) & (a[1] == b[1]))
            chk[(g[i][2], g[j][2], 'swapped' if swapped > .99 else 'same' if same > .99 else 'neither')] += 1
print('event-type check on colliding pairs (regime a, regime b, relation):', dict(chk))
