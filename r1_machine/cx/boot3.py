"""r1: virtual packages (one honest prediction file per regime) compared by paired sequence bootstrap on V2 under several COMPOSITIONS of the test set.
usage: boot3.py LABEL=n_r0,n_r1,n_r2,n_r3 [LABEL=...]     (first = base)
compositions: V2 as it is; V2 without c1; r3 sub-markets re-weighted to the TRAIN shares (c0 .557 c1 .235 c2 .207 against valid .336 .175 .489);
              regimes AND sub-markets re-weighted to the train shares (regimes train .123 .119 .329 .430 against valid .212 .185 .230 .372)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
specs = [a.split('=') for a in sys.argv[1:]]; labels = [s[0] for s in specs]; choice = [s[1].split(',') for s in specs]
names = sorted(set(n for c in choice for n in c)); MOM = moments(names); K = len(names); ix = {n: i for i, n in enumerate(names)}
def red(ch):
    R = np.zeros((N, NC, 2, 3, 3))
    for r in range(4):
        ss = np.flatnonzero(RV == r); T = np.zeros((3, K + 2)); T[0, ix[ch[r]]] = 1; T[1, K] = 1; T[2, K + 1] = 1
        R[ss] = np.einsum('ai,sckij,bj->sckab', T, MOM[ss], T)
    return R
RED = [red(c) for c in choice]; one = np.array([1.0])
clw = np.ones(N); 
for k, (tr, va) in enumerate(((.557, .336), (.235, .175), (.207, .489))): clw[(RV == 3) & (CLU == k)] = tr / va
rgw = np.array([.123 / .212, .119 / .185, .329 / .230, .430 / .372])[RV]
SC = {'V2 as it is': np.ones(N), 'V2 without c1': np.where((RV == 3) & (CLU == 1), 0.0, 1.0), 'r3 sub-markets as in train': clw, 'regimes + sub-markets as in train': clw * rgw}
CW = {'plain': np.ones(NC), 'quiet-w': np.array([1, 1, 1, 3, 5.0])}
idx = np.flatnonzero(sel(None)); rs = np.random.RandomState(11); B = 2000
def score(Rs, w): return corr(np.einsum('skab,s->kab', Rs, w), one)
for lab, cw in CW.items():
    RC = [np.einsum('sckab,c->skab', R, cw) for R in RED]
    print(f'\n[{lab}]' + ' ' * (36 - len(lab)) + ''.join(f'{l:>10s}' for l in labels) + '   | difference to ' + labels[0] + ' in 1e-4 (sd; P>0)')
    samples = [idx[rs.randint(0, len(idx), len(idx))] for _ in range(B)]
    for sn, w in SC.items():
        full = [score(R[idx], w[idx]) for R in RC]; D = np.array([[score(R[s], w[s]) for R in RC] for s in samples]); d = D[:, 1:] - D[:, :1]
        print(f'{sn:38s}' + ''.join(f'{v:10.4f}' for v in full) + '   | ' + '  '.join(f'{l} {d[:, k].mean() * 1e4:+5.1f} ({d[:, k].std() * 1e4:4.1f}; {np.mean(d[:, k] > 0):.2f})' for k, l in enumerate(labels[1:])))
