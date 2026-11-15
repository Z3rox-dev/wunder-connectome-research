"""(A1) Time order via end -> start links: state = decoded volumes ranks 1-5 of bid/ask of i0 and i1 (20 numbers, log2), at the last row (end) and first row (start) of every sequence (fp16 data).
Link A -> B if B's start equals A's end on >= 17 of 20 entries (|diff| < .03 in log2) and A != B, same regime; nearest candidate only; counts by (set of A, set of B) and V1/V2."""
import numpy as np, sys, torch, collections
from scipy.special import ndtr
sys.path.insert(0, '/workspace/cx'); from common import splits
KN = np.arange(100.0); UN = np.array([.125, .241, .469, .657])
v4 = torch.load('/workspace/cx/runs/qtd_v4.pt', weights_only=False); L = v4['L'].numpy(); AV = v4['A'].numpy(); C0 = v4['c0'].numpy(); RK = v4['rank'].numpy(); SG = v4['sign'].numpy()
QV = np.stack([np.concatenate([[0], np.cumsum(np.exp(L[r]))]) + C0[r] for r in range(4)])
def state(x, r):
    P = ndtr(x.astype(np.float64)) * 99; out = []
    for o, b in ((22, 0), (33, 1), (74, 2), (85, 3)): v = SG[b % 2][RK[b % 2]] * (np.interp(P[o:o + 11], KN, QV[r]) @ AV[b])[RK[b % 2]]; out.append(np.log2(np.maximum(v[:5], 1)))
    return np.concatenate(out)
sp = splits(); v1 = set(np.asarray(sp['v1']).tolist()); tags = []; ST = []; EN = []; RG = []
for nm in ('train', 'valid'):
    X = np.load(f'/workspace/cx/data/{nm}_x.npy', mmap_mode='r'); un = np.load(f'/workspace/cx/data/{nm}_unit.npy'); rg = np.argmin(np.abs(un[:, None] - UN[None]), 1)
    for s in range(X.shape[0]):
        ST.append(state(np.asarray(X[s, 0]), rg[s])); EN.append(state(np.asarray(X[s, -1]), rg[s])); RG.append(rg[s]); tags.append(nm if nm == 'train' else ('V1' if s in v1 else 'V2'))
ST = np.array(ST); EN = np.array(EN); RG = np.array(RG); tags = np.array(tags); links = []
for r in range(4):
    ids = np.flatnonzero(RG == r)
    for a0 in range(0, len(ids), 500):
        A = ids[a0:a0 + 500]; eq = (np.abs(EN[A][:, None, :] - ST[ids][None, :, :]) < .03).sum(-1); eq[np.arange(len(A)), np.searchsorted(ids, A)] = -1
        j = eq.argmax(1); best = eq[np.arange(len(A)), j]; second = np.sort(eq, 1)[:, -2]
        for a, jj, b_, s2 in zip(A, j, best, second):
            if b_ >= 17 and s2 < 12: links.append((a, ids[jj], r, b_))
c = collections.Counter((tags[a], tags[b]) for a, b, _, _ in links); nsz = collections.Counter(tags.tolist())
print(f'links found {len(links)} (of {len(tags)} sequences); by (end of A in, start of B in): {dict(c)}; set sizes {dict(nsz)}')
print('expected share if windows were randomly assigned: P(B in valid) =', round((nsz['V1'] + nsz['V2']) / len(tags), 3))
for src in ('train', 'V1', 'V2'):
    tot = sum(v for (a, b), v in c.items() if a == src)
    if tot: print(f'   from {src}: ' + ', '.join(f'to {b} {v / tot:.3f}' for (a, b), v in c.items() if a == src))
np.save('/workspace/cx/qt9/links.npy', np.array([(a, b, r) for a, b, r, _ in links]))
