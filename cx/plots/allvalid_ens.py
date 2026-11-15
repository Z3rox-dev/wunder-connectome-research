"""ALL-VALID (V1+V2) score per tick regime + large tick without c1, for the AVERAGE of cached valid predictions of TRAIN-ONLY models
(for them all valid is a new period, like the test): python plots/allvalid_ens.py M1+M2 [M3 ...]"""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); from common import *
sys.argv, specs = sys.argv[:1], sys.argv[1:]
exec(open('/workspace/cx/plots/v2abs.py').read().split('for n in sys.argv')[0])
allv = np.arange(len(U)); C = np.load(D + 'lt_cluster_valid.npy')
G = [allv] + [allv[reg == g] for g in range(4)] + [allv[(reg == 3) & (C != 1)]]
for spec in specs:
    ns = spec.split('+'); fs = [f'/dev/shm/q_{n}.npz' for n in ns]
    if not all(os.path.exists(f) for f in fs): print(spec, '(missing cache)'); continue
    P = sum(np.load(f)['v'].astype(np.float32) for f in fs) / len(fs); q = [wp(g, P) for g in G]
    print(f'{spec[:44]:44s} ALLV all {q[0]:.4f} | r0 {q[1]:.4f} r1 {q[2]:.4f} r2 {q[3]:.4f} r3 {q[4]:.4f} r3-noc1 {q[5]:.4f}', flush=True)
