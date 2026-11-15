"""Mask-shift robustness (FAQ: the private final test may use other moments): honest lineage scores on V2 with the TRUE mask, on ALL rows, and on rows OFF the mask."""
import numpy as np, os, sys
sys.path.insert(0, '/workspace/cx')
import fbm
from fbm import *
BASE = ['STQU_s96', 'STQU_s197', 'STQU_s300', 'STB_s96', 'STB_s197', 'STQ0_s96', 'STQ0_s197', 'STW2R_s96', 'STW2R_s197', 'STW2C_s96', 'TQU']
names = [n for n in BASE + sys.argv[1:] if os.path.exists(PRED + n + '.npy')]; K = len(names); ix = {n: i for i, n in enumerate(names)}
def g(*ns):
    v = np.zeros(K)
    for n in ns: v[ix[n]] += 1.0 / len(ns)
    return v
GR = {'OLDA': g('STQU_s96', 'STQU_s197', 'STQU_s300'), 'OLDA1': g('STQU_s96'), 'OLDB': g('STB_s96', 'STB_s197'), 'Q0': g('STQ0_s96', 'STQ0_s197'), 'W2R': g('STW2R_s96', 'STW2R_s197'), 'W2C1': g('STW2C_s96'), 'TQU': g('TQU')}
for nm, ns in (('W3T', ['STW3T_s96', 'STW3T_s197']), ('W3T1', ['STW3T_s96']), ('W3Q1', ['STW3Q_s96'])):
    ns = [n for n in ns if n in ix]
    if ns and (len(ns) > 1 or nm.endswith('1')): GR[nm] = g(*ns)
for mk in ('true', 'all', 'off'):
    MOM = moments(names, mask=mk)
    print(f'\n== mask = {mk}:        ALL      r0      r1      r2      r3   | r0 cells ' + ' '.join(f'{c:>7s}' for c in CELLN) + ' | r3 cells ' + ' '.join(f'{c:>7s}' for c in CELLN))
    for nm, v in GR.items():
        print(f'{nm:18s}' + f'{compose_score(MOM, [v] * 4):8.4f}' + ''.join(f'{corr(agg(MOM, sel(r)), v):8.4f}' for r in range(4)) + '   |          ' + ' '.join(f'{corr(agg(MOM, sel(0), [c]), v):7.4f}' for c in range(NC)) + ' |          ' + ' '.join(f'{corr(agg(MOM, sel(3), [c]), v):7.4f}' for c in range(NC)), flush=True)
    A0 = agg(MOM, sel()); print('   weight share by regime: ' + ' '.join(f'r{r} {agg(MOM, sel(r))[0, K + 1, K + 1] / A0[0, K + 1, K + 1]:.3f}' for r in range(4)) + '   | cell share r0: ' + ' '.join(f'{agg(MOM, sel(0), [c])[0, K + 1, K + 1] / agg(MOM, sel(0))[0, K + 1, K + 1]:.3f}' for c in range(NC)) + ' r3: ' + ' '.join(f'{agg(MOM, sel(3), [c])[0, K + 1, K + 1] / agg(MOM, sel(3))[0, K + 1, K + 1]:.3f}' for c in range(NC)))
