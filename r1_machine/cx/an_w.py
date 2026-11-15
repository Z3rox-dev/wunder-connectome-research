import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
names = ['TQU', 'STW4T_s96', 'STQU_s96']; MOM = moments(names); K = len(names)
W = MOM[:, :, :, K + 1, K + 1].sum((1, 2))          # total weight per sequence (both targets)
for split, nm in ((V2, 'V2'), (V1, 'V1')):
    print(f'=== {nm}')
    for r in range(4):
        s = np.flatnonzero(sel(r, split)); w = W[s]; o = np.argsort(-w); cw = np.cumsum(w[o]) / w.sum()
        top = s[o[:max(1, len(s) // 10)]]; rest = s[o[max(1, len(s) // 10):]]
        mt = np.zeros(N, bool); mt[top] = True; mr = np.zeros(N, bool); mr[rest] = True
        v = onehot(K, 1 if r else 2)
        print(f'r{r}: {len(s)} seq; weight share of the top 1% / 5% / 10% / 25% of sequences: {cw[max(0, len(s) // 100 - 1)]:.3f} / {cw[len(s) // 20 - 1]:.3f} / {cw[len(s) // 10 - 1]:.3f} / {cw[len(s) // 4 - 1]:.3f}; score of the student on the top-10% sequences {corr(agg(MOM, mt), v):.4f}, on the rest {corr(agg(MOM, mr), v):.4f}, all {corr(agg(MOM, sel(r, split)), v):.4f}; teacher {corr(agg(MOM, mt), onehot(K, 0)):.4f} / {corr(agg(MOM, mr), onehot(K, 0)):.4f}')
# how much do two random halves of V2 differ (same model)?
rs = np.random.RandomState(0); d = []
for _ in range(200):
    h = rs.rand(N) < .5; a = compose_score(MOM, [onehot(K, 2), onehot(K, 1), onehot(K, 1), onehot(K, 1)], np.flatnonzero(sel(None, V2) & h)); b = compose_score(MOM, [onehot(K, 2), onehot(K, 1), onehot(K, 1), onehot(K, 1)], np.flatnonzero(sel(None, V2) & ~h)); d.append(a - b)
print(f'global score difference between two random halves of V2 (same students): sd {np.std(d):.4f}')
