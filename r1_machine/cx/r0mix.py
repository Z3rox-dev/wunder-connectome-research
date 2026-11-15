"""r1: is a WorldLOB student worth adding to the minGRU pair on r0?  honest students, V2, PyTorch level.
score of  (1 - w) * (.65 STQU_s96 + .35 STQU_s197) + w * OTHER  on r0, per cell and quiet-weighted, with a split-half choice of w.  usage: r0mix.py OTHER [OTHER ...]"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
others = sys.argv[1:]; names = ['STQU_s96', 'STQU_s197'] + others; MOM = moments(names); s0 = sel(0, V2); A = agg(MOM, s0); AQ = agg(MOM, s0, cw=[1, 1, 1, 3, 5]); K = len(names)
def vec(w, j): v = np.zeros(K); v[0] = .65 * (1 - w); v[1] = .35 * (1 - w); v[2 + j] = w; return v
print('r0 on V2:  singles ' + '  '.join(f'{n} {corr(A, np.eye(K)[i]):.4f}' for i, n in enumerate(names)))
for j, o in enumerate(others):
    print(f'--- pair + w * {o}       all      QW | ' + ' '.join(f'{c:>8s}' for c in CELLN))
    for w in (0, .1, .2, .3, .4, .5, .7, 1.0):
        v = vec(w, j); print(f'   w={w:<4}                 {corr(A, v):.4f}  {corr(AQ, v):.4f} | ' + ' '.join(f'{corr(agg(MOM, s0, [c]), v):8.4f}' for c in range(NC)))
    ws = np.linspace(0, 1, 21); g = []; bw = []
    for sd in range(20):
        h = np.random.RandomState(7 + sd).rand(N) < .5
        for hh in (True, False):
            Af = agg(MOM, s0 & (h == hh)); At = agg(MOM, s0 & (h != hh)); b = max(ws, key=lambda q: corr(Af, vec(q, j))); bw.append(b); g.append(corr(At, vec(b, j)) - corr(At, vec(0, j)))
    print(f'   split-half: w chosen {np.mean(bw):.2f} +- {np.std(bw):.2f}, gain out of sample {np.mean(g) * 1e4:+.1f}e-4 +- {np.std(g) / np.sqrt(len(g)) * 1e4:.1f}e-4')
