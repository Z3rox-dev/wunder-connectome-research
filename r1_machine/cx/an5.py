"""r0 production students of RT97 (MA15SV/MA25SV, old F-teacher MQAF) vs RT98 (MA15WF/MA25WF, super-teacher SUPA/SUPAF with 30% WorldLOB on r0): valid, IN-SAMPLE for both (same exposure), by quiet cell."""
import numpy as np, os, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
names = [n for n in ('MA15SV_s96', 'MA25SV_s197', 'MA15WF_s96', 'MA25WF_s197', 'STQU_s96cpu', 'STQU_s96', 'TQU') if os.path.exists(PRED + n + '.npy')]; K = len(names); ix = {n: i for i, n in enumerate(names)}
MOM = moments(names, tag='r0prod')
def g(d):
    v = np.zeros(K)
    for n, w in d.items(): v[ix[n]] = w
    return v
GR = {'RT97 r0 (SV .5/.5)': g({'MA15SV_s96': .5, 'MA25SV_s197': .5}), 'RT98 r0 (WF .65/.35)': g({'MA15WF_s96': .65, 'MA25WF_s197': .35}), 'RT98 r0 (WF .5/.5)': g({'MA15WF_s96': .5, 'MA25WF_s197': .5}),
      'MA15SV': g({'MA15SV_s96': 1}), 'MA15WF': g({'MA15WF_s96': 1}), 'MA25SV': g({'MA25SV_s197': 1}), 'MA25WF': g({'MA25WF_s197': 1}), 'mix SV+WF all4': g({'MA15SV_s96': .25, 'MA25SV_s197': .25, 'MA15WF_s96': .25, 'MA25WF_s197': .25})}
for extra in ('STQU_s96cpu', 'STQU_s96', 'TQU'):
    if extra in ix: GR[extra + ' (honest ref)'] = g({extra: 1})
for nm, spl in (('ALL valid (in-sample)', np.arange(N)), ('V2', V2), ('V1', V1)):
    s0 = sel(0, spl); A = agg(MOM, s0)
    print(f'\n== r0, {nm}: weight share ' + ' '.join(f'{agg(MOM, s0, [c])[0, K + 1, K + 1] / A[0, K + 1, K + 1]:.3f}' for c in range(NC)))
    print(f"{'':26s}{'r0':>8s}{'QW':>8s} | " + ' '.join(f'{c:>8s}' for c in CELLN))
    for k, v in GR.items():
        print(f'{k:26s}{corr(A, v):8.4f}{corr(agg(MOM, s0, cw=[1, 1, 1, 3, 5]), v):8.4f} | ' + ' '.join(f'{corr(agg(MOM, s0, [c]), v):8.4f}' for c in range(NC)))
