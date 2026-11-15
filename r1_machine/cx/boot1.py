"""r1: how sure are the differences between honest packages?  paired bootstrap over the V2 sequences of the GLOBAL score (and quiet-weighted 1/1/1/3/5), kernel predictions run like the site.
usage: boot1.py BASE NAME [NAME ...]"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
names = sys.argv[1:]; MOM = moments(names); K = len(names); idx = V2; rs = np.random.RandomState(11); B = 2000
def gscore(M, v, cw=None):      # global weighted Pearson over all regimes from summed moments
    return corr(np.einsum('sckij,c->kij', M, np.ones(NC) if cw is None else np.asarray(cw, float)), v)
E = np.eye(K); base = {}; print(f'{"":10s}' + ''.join(f'{n:>12s}' for n in names))
for lab, cw in (('plain', None), ('quiet-w', [1, 1, 1, 3, 5])):
    print(f'{lab:10s}' + ''.join(f'{gscore(MOM[idx], E[k], cw):12.4f}' for k in range(K)))
D = {lab: np.zeros((B, K)) for lab in ('plain', 'quiet-w')}
for b in range(B):
    s = idx[rs.randint(0, len(idx), len(idx))]; M = MOM[s]
    for lab, cw in (('plain', None), ('quiet-w', [1, 1, 1, 3, 5])):
        A = np.einsum('sckij,c->kij', M, np.ones(NC) if cw is None else np.asarray(cw, float)); D[lab][b] = [corr(A, E[k]) for k in range(K)]
for lab in D:
    d = D[lab][:, 1:] - D[lab][:, :1]
    print(f'{lab}: difference to {names[0]}  ' + '  '.join(f'{n} {d[:, k].mean() * 1e4:+.1f}e-4 (sd {d[:, k].std() * 1e4:.1f}, P>0 {np.mean(d[:, k] > 0):.2f})' for k, n in enumerate(names[1:])))
