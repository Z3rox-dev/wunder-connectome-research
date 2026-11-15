"""r1: paired bootstrap over the V2 sequences of the differences between honest packages BY SUB-MARKET of r3 (c0 / c1 / c2) and of the global score without c1.
Site history (LIBRO): gains concentrated in c1 never reached the site; the cell to look at for r3 is "r3 without c1".
usage: boot2.py BASE NAME [NAME ...]"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
names = sys.argv[1:]; MOM = moments(names); K = len(names); E = np.eye(K); rs = np.random.RandomState(11); B = 2000
inV2 = sel(None); r3 = sel(3); c1 = sel(3, clu=1)
G = {'r3': r3, 'r3 no c1': sel(3, notclu=1), 'c0': sel(3, clu=0), 'c1': c1, 'c2': sel(3, clu=2), 'global': inV2, 'global no c1': inV2 & ~c1}
CW = {'plain': np.ones(NC), 'quiet-w': np.array([1, 1, 1, 3, 5.0])}
MS = {lab: np.einsum('sckij,c->skij', MOM, cw) for lab, cw in CW.items()}
wtot = MS['plain'][:, :, K + 1, K + 1].sum(1)
print('weight share inside r3: ' + '  '.join(f'{g} {wtot[G[g]].sum() / wtot[r3].sum():.3f}' for g in ('c0', 'c1', 'c2')) + f'   sequences: ' + '  '.join(f'{g} {int(G[g].sum())}' for g in ('c0', 'c1', 'c2')))
for lab in CW:
    M = MS[lab]; print(f'\n[{lab}]' + ' ' * (14 - len(lab)) + ''.join(f'{n:>12s}' for n in names))
    for g, m in G.items(): print(f'{g:16s}' + ''.join(f'{corr(M[m].sum(0), E[k]):12.4f}' for k in range(K)))
idx = np.flatnonzero(inV2); D = {(lab, g): np.zeros((B, K)) for lab in CW for g in G}
for b in range(B):
    s = idx[rs.randint(0, len(idx), len(idx))]
    for lab in CW:
        M = MS[lab][s]
        for g, m in G.items():
            A = M[m[s]].sum(0); D[(lab, g)][b] = [corr(A, E[k]) for k in range(K)]
for lab in CW:
    print(f'\n[{lab}] difference to {names[0]} in 1e-4 (sd; P>0)')
    for g in G:
        d = D[(lab, g)][:, 1:] - D[(lab, g)][:, :1]
        print(f'{g:16s}' + '  '.join(f'{n} {d[:, k].mean() * 1e4:+6.1f} ({d[:, k].std() * 1e4:4.1f}; {np.mean(d[:, k] > 0):.2f})' for k, n in enumerate(names[1:])))
