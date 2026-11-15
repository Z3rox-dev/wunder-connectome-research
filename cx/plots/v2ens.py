"""V2 score per tick regime of the AVERAGE of cached valid predictions: python plots/v2ens.py M1+M2[+M3] [M4+M5 ...]"""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); from common import *
sys.argv, specs = sys.argv[:1], sys.argv[1:]
exec(open('/workspace/cx/plots/v2abs.py').read().split('for n in sys.argv')[0])
for spec in specs:
    ns = spec.split('+'); fs = [f'/dev/shm/q_{n}.npz' for n in ns]
    if not all(os.path.exists(f) for f in fs): print(spec, '(missing cache)'); continue
    P = sum(np.load(f)['v'].astype(np.float32) for f in fs) / len(fs); q = [wp(g, P) for g in G]
    print(f'{spec:30s} V2 all {q[0]:.4f} | r0 {q[1]:.4f} r1 {q[2]:.4f} r2 {q[3]:.4f} r3 {q[4]:.4f}', flush=True)
