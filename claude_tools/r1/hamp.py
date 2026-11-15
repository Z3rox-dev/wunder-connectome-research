"""hold judge: sensitivity of a package's score to an amplitude factor g (toward zero) applied on regime x age cells, with paired bootstrap over hold pieces.
usage: hamp.py NAME"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj as H
name = sys.argv[1]; MOM = H.moments([name]); RH = H.RH; NC = H.NC          # (400, NC, 2, 3, 3) basis [p, y, 1]
def red(gc, idx=None):
    A = MOM if idx is None else MOM[idx]; rr = RH if idx is None else RH[idx]; tot = np.zeros((2, 3, 3))
    for r in range(4):
        s = A[rr == r].sum(0)                        # (NC, 2, 3, 3)
        for c in range(NC):
            D = np.diag([gc[r, c], 1.0, 1.0]); tot += np.einsum('ij,kjl,lm->kim', D, s[c], D)
    return H.corr(tot, np.array([1.0]))
base = red(np.ones((4, NC))); print(f'{name}: hold {base:.5f}')
rs = np.random.RandomState(3); BI = [rs.randint(0, 400, 400) for _ in range(300)]
G = (.7, .8, .9, 1.1, 1.2, 1.3, 1.5)
print(f"{'cells':22s}" + ''.join(f'{g:>9.2f}' for g in G) + '   (delta 1e-5)   | g=1.2: sd, P>0')
SETS = (('r3 all', [3], range(5)), ('r3 age<20', [3], [0]), ('r3 age 20-100', [3], [1]), ('r3 age>=100', [3], [2, 3, 4]), ('r3 age>=300', [3], [3, 4]), ('r3 age 100-300', [3], [2]),
        ('r0 all', [0], range(5)), ('r0 age<20', [0], [0]), ('r0 age>=20', [0], [1, 2, 3, 4]), ('r1 all', [1], range(5)), ('r1 age>=20', [1], [1, 2, 3, 4]), ('r2 all', [2], range(5)), ('r2 age>=20', [2], [1, 2, 3, 4]),
        ('r0-r2 all', [0, 1, 2], range(5)), ('all age>=100', [0, 1, 2, 3], [2, 3, 4]), ('all age 20-100', [0, 1, 2, 3], [1]), ('all age<20', [0, 1, 2, 3], [0]))
for lab, regs, cells in SETS:
    line = f'{lab:22s}'
    for g in G:
        gc = np.ones((4, NC))
        for r in regs: gc[r, list(cells)] = g
        line += f'{(red(gc) - base) * 1e5:9.1f}'
    gc = np.ones((4, NC))
    for r in regs: gc[r, list(cells)] = 1.2
    d = np.array([red(gc, ii) - red(np.ones((4, NC)), ii) for ii in BI])
    print(line + f'   | {d.std() * 1e5:6.1f} {np.mean(d > 0):.2f}')
