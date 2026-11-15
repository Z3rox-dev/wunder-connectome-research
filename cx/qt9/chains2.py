"""(3) Chain structure from end->start links (train and valid), and a test for missing windows: slow-level similarity (mean log2 volumes ranks 1-10 of i0/i1 bid/ask over the last / first
1000 rows, fp16 decode) for linked pairs (gap 0), train pairs two steps apart (A->B->C: A vs C = gap of one window), random pairs; then for unlinked ends, the best unlinked start."""
import numpy as np, sys, torch, collections
from scipy.special import ndtr
sys.path.insert(0, '/workspace/cx'); from common import splits
KN = np.arange(100.0); UN = np.array([.125, .241, .469, .657]); NT = 10607
v4 = torch.load('/workspace/cx/runs/qtd_v4.pt', weights_only=False); L = v4['L'].numpy(); AV = v4['A'].numpy(); C0 = v4['c0'].numpy(); RK = v4['rank'].numpy(); SG = v4['sign'].numpy()
QV = np.stack([np.concatenate([[0], np.cumsum(np.exp(L[r]))]) + C0[r] for r in range(4)])
def lev(x, r):
    P = ndtr(x.astype(np.float64)) * 99; out = []
    for o, b in ((22, 0), (33, 1), (74, 2), (85, 3)): v = SG[b % 2][RK[b % 2]][None] * (np.interp(P[:, o:o + 11], KN, QV[r]) @ AV[b])[:, RK[b % 2]]; out.append(np.log2(np.maximum(v, 1)).mean(0))
    return np.concatenate(out)
Lk = np.load('/workspace/cx/qt9/links.npy'); nxt = {}; prv = {}
for a, b, r in Lk: nxt[int(a)] = int(b); prv[int(b)] = int(a)
RG = np.r_[np.argmin(np.abs(np.load('/workspace/cx/data/train_unit.npy')[:, None] - UN[None]), 1), np.argmin(np.abs(np.load('/workspace/cx/data/valid_unit.npy')[:, None] - UN[None]), 1)]
for nm, ids in (('train', range(NT)), ('valid', range(NT, NT + 1873))):
    ids = list(ids); heads = [i for i in ids if i not in prv]; lens = []
    for h in heads:
        n = 1; c = h
        while c in nxt and n < 100000: c = nxt[c]; n += 1
        lens.append(n)
    lens = np.array(lens); print(f'{nm}: sequences {len(ids)}, chains {len(heads)}, length mean {lens.mean():.2f} max {lens.max()} quantiles 50/90/99 {np.quantile(lens, [.5, .9, .99])}, singletons {np.mean(lens == 1):.3f}, share of seqs with a successor {np.mean([i in nxt for i in ids]):.3f}', flush=True)
X = {'train': np.load('/workspace/cx/data/train_x.npy', mmap_mode='r'), 'valid': np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r')}
def get(i, part):
    nm, s = ('train', i) if i < NT else ('valid', i - NT); x = np.asarray(X[nm][s, -1000:] if part == 'end' else X[nm][s, :1000]); return lev(x, RG[i])
rs = np.random.RandomState(0); D = {}
cand = [a for a in nxt if a < NT and nxt[a] in nxt][:600]; D['gap0'] = [np.abs(get(a, 'end') - get(nxt[a], 'start')).mean() for a in cand[:300]]
D['gap1'] = [np.abs(get(a, 'end') - get(nxt[nxt[a]], 'start')).mean() for a in cand[:300]]
rp = []
for _ in range(300):
    a = rs.randint(NT); b = rs.choice(np.flatnonzero(RG[:NT] == RG[a])); rp.append(np.abs(get(a, 'end') - get(int(b), 'start')).mean())
D['random'] = rp
for k, v in D.items(): print(f'level distance {k}: quantiles 10/50/90 {np.quantile(v, [.1, .5, .9]).round(3)}', flush=True)
thr = np.quantile(D['gap1'], .5)
for nm, rng in (('train', (0, NT)), ('valid', (NT, NT + 1873))):
    ids = np.arange(*rng); ends = [i for i in ids if i not in nxt]; starts = [i for i in ids if i not in prv]; sub = ends[:: max(1, len(ends) // 250)]
    S = {r: np.array([get(j, 'start') for j in starts if RG[j] == r]) for r in range(4)}; hit = 0; tot = 0
    for a in sub:
        Sr = S[RG[a]]
        if len(Sr) == 0: continue
        d = np.abs(Sr - get(a, 'end')[None]).mean(1).min(); hit += d < thr; tot += 1
    print(f'{nm}: unlinked ends {len(ends)}, unlinked starts {len(starts)}; share of tested unlinked ends whose best unlinked start is closer than the median gap-1 distance ({thr:.3f}): {hit / max(tot, 1):.3f} (n {tot})', flush=True)
