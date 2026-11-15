"""local sensitivity of the honest package score to an amplitude factor applied by age cell (rows since the last i0 quote change).
usage: amp_age.py NAME   (prediction file under /dev/shm/pred).  cells: 0-20 / 20-100 / 100-300 / 300-1k / >=1k"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
name = sys.argv[1]; MOM = moments([name])            # (N, NC, 2, 3, 3) basis [P, y, 1]
def score(gc):                                       # gc (4 regimes, NC) amplitude per regime and cell
    tot = np.zeros((2, 3, 3))
    for r in range(4):
        s = sel(r, V2)
        for c in range(NC):
            a = MOM[s, c].sum(0).copy(); D = np.diag([gc[r, c], 1.0, 1.0]); tot += np.einsum('ij,kjl,lm->kim', D, a, D)
    return corr(tot, [1.0])
base = score(np.ones((4, NC))); print(f'{name}: honest V2 {base:.5f}')
def sh(r, cells):
    s = sel(r, V2); a = MOM[s].sum(0); return a[cells][:, :, 2, 2].sum() / MOM[V2].sum((0, 1))[:, 2, 2].sum()
print('delta in 1e-5 for amplitude factor g on the given cells (other cells 1.0)')
print(f"{'cells':28s}{'wshare':>7s}" + ''.join(f'{g:>8.2f}' for g in (.6, .75, .9, 1.1, 1.25, 1.5)))
for lab, regs, cells in (('r3 age>=100', [3], [2, 3, 4]), ('r3 age>=300', [3], [3, 4]), ('r3 age<20', [3], [0]), ('r3 age 20-100', [3], [1]),
                         ('r0 age>=100', [0], [2, 3, 4]), ('r0 age>=20', [0], [1, 2, 3, 4]), ('r0 age<20', [0], [0]),
                         ('r1 age>=100', [1], [2, 3, 4]), ('r2 age>=100', [2], [2, 3, 4]), ('r1+r2 age>=20', [1, 2], [1, 2, 3, 4]),
                         ('all regimes age>=100', [0, 1, 2, 3], [2, 3, 4]), ('all regimes age>=300', [0, 1, 2, 3], [3, 4]), ('all regimes age<20', [0, 1, 2, 3], [0]),
                         ('r0 all', [0], [0, 1, 2, 3, 4]), ('r1 all', [1], [0, 1, 2, 3, 4]), ('r2 all', [2], [0, 1, 2, 3, 4]), ('r3 all', [3], [0, 1, 2, 3, 4])):
    line = f'{lab:28s}{sum(sh(r, cells) for r in regs):7.3f}'
    for g in (.6, .75, .9, 1.1, 1.25, 1.5):
        gc = np.ones((4, NC))
        for r in regs: gc[r, cells] = g
        line += f'{(score(gc) - base) * 1e5:8.1f}'
    print(line)
