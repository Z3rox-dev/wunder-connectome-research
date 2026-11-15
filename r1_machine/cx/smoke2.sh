#!/bin/bash
# full-length smoke test of agy s RT102 (r3 pair) on all 937 V2 sequences through solution.py like the site.  Scores are IN SAMPLE: only finiteness / amplitude / no crash matter.
cd /workspace/cx; PY=/venv/main/bin/python
$PY run_pkg_v2.py /workspace/out/agy_RT102_r3pair SMK_RT102r3 v2 14 > logs/smoke_RT102r3.log 2>&1
$PY - > logs/smoke2.log 2>&1 <<"PYEOF"
import numpy as np, sys
sys.path.insert(0, "/workspace/cx")
from fbm import *
for n in ("SMK_RT102r3", "SMK_RT102sk"):
    P = np.load(PRED + n + ".npy", mmap_mode="r"); bad = 0; mx = 0.0; z = 0
    for s in V2:
        p = np.asarray(P[s], np.float32); bad += int((~np.isfinite(p)).sum()); mx = max(mx, float(np.abs(p).max())); z += int((np.abs(p[WARM:]).max(1) == 0).sum())
    print(n, "non-finite values:", bad, " max |prediction|:", round(mx, 3), " rows >= 99 with both outputs exactly 0:", z)
A = np.load(PRED + "SMK_RT102r3.npy", mmap_mode="r"); B = np.load(PRED + "SMK_RT102sk.npy", mmap_mode="r")
for r in range(4):
    ii = V2[RV[V2] == r][:60]; a = np.concatenate([np.asarray(A[s], np.float32)[WARM:].ravel() for s in ii]); b = np.concatenate([np.asarray(B[s], np.float32)[WARM:].ravel() for s in ii])
    print("r%d  RT102 r3pair vs RT102sk: corr %.5f  max diff %.4f  rms ratio %.4f" % (r, np.corrcoef(a, b)[0, 1], np.abs(a - b).max(), np.sqrt((a ** 2).mean() / (b ** 2).mean())))
PYEOF
$PY cells.py 0,1,2,3 SMK_RT102r3 SMK_RT102sk 2>&1 | tail -n 2 >> logs/smoke2.log
echo SMOKE2_DONE >> logs/smoke2.log
