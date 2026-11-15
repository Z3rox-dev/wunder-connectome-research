"""Generic honest cell table.  usage: python cells.py REGS(e.g. 0 or 1,2,3) NAME [NAME ...] [GROUP=NAME+NAME ...] [--split v2|v1|all]
prints for every name / group: score on each requested regime (V2, true mask), quiet-weighted (1,1,1,3,5) and the five age cells."""
import numpy as np, os, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
args = [a for a in sys.argv[1:] if not a.startswith('--')]; split = V2
if '--split' in sys.argv: split = {'v2': V2, 'v1': V1, 'all': np.arange(N)}[sys.argv[sys.argv.index('--split') + 1]]; args = [a for a in args if a not in ('v2', 'v1', 'all')]
regs = [int(r) for r in args[0].split(',')]; singles = [a for a in args[1:] if '=' not in a]; groups = [a for a in args[1:] if '=' in a]
names = list(dict.fromkeys(singles + [n for g in groups for n in g.split('=')[1].split('+')]))
missing = [n for n in names if not os.path.exists(PRED + n + '.npy')]
assert not missing, missing
K = len(names); ix = {n: i for i, n in enumerate(names)}; MOM = moments(names)
def g(ns):
    v = np.zeros(K)
    for n in ns: v[ix[n]] += 1.0 / len(ns)
    return v
rows = [(n, g([n])) for n in singles] + [(gr.split('=')[0], g(gr.split('=')[1].split('+'))) for gr in groups]
for r in regs:
    s = sel(r, split); A = agg(MOM, s)
    print(f'\n== r{r}  (cell weight share ' + ' '.join(f'{agg(MOM, s, [c])[0, K + 1, K + 1] / A[0, K + 1, K + 1]:.3f}' for c in range(NC)) + ')')
    print(f"{'':22s}{'all':>8s}{'QW':>8s} | " + ' '.join(f'{c:>8s}' for c in CELLN) + ('  |     r3n      c0      c1      c2' if r == 3 else ''))
    for nm, v in rows:
        line = f'{nm:22s}{corr(A, v):8.4f}{corr(agg(MOM, s, cw=[1, 1, 1, 3, 5]), v):8.4f} | ' + ' '.join(f'{corr(agg(MOM, s, [c]), v):8.4f}' for c in range(NC))
        if r == 3: line += '  | ' + f'{corr(agg(MOM, sel(3, split, notclu=1)), v):8.4f}' + ''.join(f'{corr(agg(MOM, sel(3, split, clu=c)), v):8.4f}' for c in range(3))
        print(line)
if len(regs) == 4:
    print('\n== global (V2): ' + '  '.join(f'{nm} {compose_score(MOM, [v] * 4, split):.4f}' for nm, v in rows))
