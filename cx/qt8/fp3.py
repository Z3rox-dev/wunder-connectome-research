"""Verify anchor collisions: for each colliding pair, offset from the anchor, then share of equal a7 counts over the whole overlap (and its length)."""
import numpy as np, collections
exec(open('/workspace/cx/qt8/fp2.py').read().split("H = collections.defaultdict(set)")[0])
H = collections.defaultdict(list); C = {}
for nm in ('train', 'valid'):
    X = np.load(f'/workspace/cx/data/{nm}_x.npy', mmap_mode='r'); un = np.load(f'/workspace/cx/data/{nm}_unit.npy'); rg = np.argmin(np.abs(un[:, None] - UN[None]), 1)
    for s in range(X.shape[0]):
        c = counts(np.asarray(X[s, :, 111], np.float64), rg[s]); C[(nm, s)] = (c, int(rg[s])); thr = max(np.quantile(c, .999), 6); idx = np.flatnonzero(c >= thr); idx = idx[(idx >= 16) & (idx < len(c) - 32)][:60]
        for i in idx: H[c[i - 16:i + 32].tobytes()].append((nm, s, int(i)))
cand = set()
for v in H.values():
    for a in range(len(v)):
        for b in range(a + 1, len(v)):
            if v[a][:2] != v[b][:2]: cand.add((v[a][:2], v[b][:2], v[b][2] - v[a][2]))
res = collections.Counter(); ex = []
for A, B, d in cand:
    ca, ra = C[A]; cb, rb = C[B]
    if d >= 0: ov_a = ca[:len(ca) - d]; ov_b = cb[d:]
    else: ov_a = ca[-d:]; ov_b = cb[:len(cb) + d]
    eq = np.mean(ov_a == ov_b); res[(min(ra, rb), max(ra, rb), 'match' if eq > .99 else 'partial' if eq > .5 else 'chance')] += 1
    if eq > .5 and len(ex) < 8: ex.append((A, B, d, len(ov_a), round(float(eq), 4)))
print('verified candidate pairs:', dict(res)); print('examples (seq A, seq B, offset, overlap rows, equal share):', ex)
