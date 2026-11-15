"""Same windows at ANY offset?  Anchors = rows with a high a7 count (rare); key = a7 counts of rows [i-16, i+32).  Index all sequences (train fp16 + valid fp16), report cross-sequence collisions."""
import numpy as np, collections
UN = np.array([.125, .241, .469, .657]); V7 = [np.load(f'/workspace/cx/qt4/ext_vals_r{r}.npz')['v7'].astype(np.float64) for r in range(4)]
def counts(z, r):
    v = V7[r]; i = np.clip(np.searchsorted(v, z), 1, len(v) - 1); return np.where(np.abs(z - v[i - 1]) <= np.abs(z - v[i]), i - 1, i)
H = collections.defaultdict(set); nanch = []
for nm in ('train', 'valid'):
    X = np.load(f'/workspace/cx/data/{nm}_x.npy', mmap_mode='r'); un = np.load(f'/workspace/cx/data/{nm}_unit.npy'); rg = np.argmin(np.abs(un[:, None] - UN[None]), 1)
    for s in range(X.shape[0]):
        c = counts(np.asarray(X[s, :, 111], np.float64), rg[s]); thr = max(np.quantile(c, .999), 6); idx = np.flatnonzero(c >= thr); idx = idx[(idx >= 16) & (idx < len(c) - 32)][:60]; nanch.append(len(idx))
        for i in idx: H[c[i - 16:i + 32].tobytes()].add((nm, s, int(rg[s])))
    print(nm, 'indexed', flush=True)
col = [v for v in H.values() if len({(a, b) for a, b, _ in v}) > 1]; pairs = collections.Counter()
for v in col:
    v = sorted(v)
    for i in range(len(v)):
        for j in range(i + 1, len(v)): pairs[(v[i][2], v[j][2])] += 1
print(f'anchors per sequence median {np.median(nanch):.0f}; distinct keys {len(H)}; keys shared by >1 sequence {len(col)}; by regime pair {dict(pairs)}')
if col: print('examples:', [sorted(v)[:3] for v in col[:5]])
