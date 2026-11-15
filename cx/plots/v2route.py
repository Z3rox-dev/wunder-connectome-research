"""V2 score of a ROUTED combination: small ticks from the average of A models, large tick from the average of B models.
python plots/v2route.py A1+A2/B1+B2+B3 [...] (cached q_ names)."""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); from common import *
sys.argv, specs = sys.argv[:1], sys.argv[1:]
exec(open('/workspace/cx/plots/v2abs.py').read().split('for n in sys.argv')[0])
def avg(s): return sum(np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in s.split('+')) / len(s.split('+'))
for spec in specs:
    a, b = spec.split('/'); P = np.where((reg == 3)[:, None, None], avg(b), avg(a)); q = [wp(g, P) for g in G]
    print(f'{spec:60s} V2 all {q[0]:.4f} | r0 {q[1]:.4f} r1 {q[2]:.4f} r2 {q[3]:.4f} r3 {q[4]:.4f}', flush=True)
