"""Valid-period judge, twin of fx_hj.py: V2 = 937 valid pieces never seen by honest students (their V1 neighbours are in training), TRUE mask.
Same command line as fx_hj.py:  fx_vj.py NAME [NAME ...] [G=A+B | G=A:w+B:w]      (files /dev/shm/pred/NAME.npy)
Prints per regime / r3 without c1 / global levels and paired bootstrap differences to the first row (1e-4)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
args = sys.argv[1:]; singles = [a for a in args if '=' not in a]; groups = [a for a in args if '=' in a]
names = list(dict.fromkeys(singles + [n.split(':')[0] for g in groups for n in g.split('=')[1].split('+')])); K = len(names); ix = {n: i for i, n in enumerate(names)}
MOM = moments(names)
def gv(ns):
    v = np.zeros(K)
    for n in ns:
        if ':' in n: nn, w = n.split(':'); v[ix[nn]] += float(w)
        else: v[ix[n]] += 1.0 / len(ns)
    return v
rows = [(n, gv([n])) for n in singles] + [(g.split('=')[0], gv(g.split('=')[1].split('+'))) for g in groups]
G = MOM.sum(1); c1 = sel(3, clu=1); inV2 = sel(None)
GS = {'r0': sel(0), 'r1': sel(1), 'r2': sel(2), 'r3': sel(3), 'r3noc1': sel(3, notclu=1), 'global': inV2, 'glob_noc1': inV2 & ~c1}
wt = G[:, 0, K + 1, K + 1]; print('V2 pieces per regime:', [int(GS[f'r{r}'].sum()) for r in range(4)], '  weight shares:', np.round([wt[GS[f'r{r}']].sum() / wt[inV2].sum() for r in range(4)], 3).tolist())
if '-cells' in sys.argv or True:
    for r in range(4):
        A = MOM[GS[f'r{r}']]; print(f'== r{r} V2 by age cell: ' + ' '.join(f'{c:>8s}' for c in CELLN))
        for n, v in rows: print(f'{n:22s}' + ' '.join(f'{corr(A[:, c].sum(0), v):8.4f}' for c in range(NC)))
print('\n' + ' ' * 22 + ''.join(f'{g:>10s}' for g in GS))
for n, v in rows: print(f'{n:22s}' + ''.join(f'{corr(G[m].sum(0), v):10.5f}' for g, m in GS.items()))
idx = np.flatnonzero(inV2); rs = np.random.RandomState(5); Bn = 1000; R = len(rows); d = {g: np.zeros((Bn, R)) for g in GS}
for b in range(Bn):
    s = idx[rs.randint(0, len(idx), len(idx))]; g_ = G[s]
    for g, m in GS.items(): A = g_[m[s]].sum(0); d[g][b] = [corr(A, v) for n, v in rows]
print(f'\npaired bootstrap over V2 pieces: difference to {rows[0][0]} in 1e-4 (sd; P>0)')
for g in GS:
    dd = d[g][:, 1:] - d[g][:, :1]; print(f'  {g:10s}' + '  '.join(f'{rows[k + 1][0]} {dd[:, k].mean() * 1e4:+6.1f} ({dd[:, k].std() * 1e4:4.1f}; {np.mean(dd[:, k] > 0):.2f})' for k in range(R - 1)))
