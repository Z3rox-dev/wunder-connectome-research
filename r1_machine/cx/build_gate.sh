#!/bin/bash
# r1 (session Fable), 11-13: package with the AGE-GATED WorldLOB5 partner on r0 (audit of the r0 model: honest +.0011 on r0, +.00035 global, no retraining, no C change).
#   r0: minGRU pair, plus the UNMIRRORED WL5 student with share W0 while the last i0 quote change is at most T0 rows old (linear to 0 at 300 rows)   [a_qmix row 0 = W0,0,0,T0]
#   r1/r2: the mirrored WL5 student alone;   r3: as given (single WL5 or the WL5 + WL4 pair).   The r0 partner only runs on r0 sequences (zero weight elsewhere = skipped by the kernel).
# usage: build_gate.sh NAME "A_mg specs" WL_R12.pt WL_R0.pt "WB specs" [W0=0.5] [T0=100]
cd /workspace/cx
NAME=$1; AMG=$2; W12=$3; WR0=$4; WB=$5; W0=${6:-0.5}; T0=${7:-100}
V=/workspace/out/$NAME; rm -rf $V; mkdir -p /workspace/out
md5sum agy_exp/wlob5_c.c | grep -q "^167187d3f1d1288bb8477e839b570d5b" || { echo "kernel is not the patched one"; exit 1; }
grep -q "3e-2" agy_exp/build_wlob5_sub.py || { echo "builder without the fallback tolerance"; exit 1; }
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 /venv/main/bin/python agy_exp/build_wlob5_sub.py $V /workspace/out/submission_${NAME}.zip --base_zip /workspace/submission_RT91ab_teachAB_F2_int8.zip \
  --A_mg $AMG --WA $W12:0.0,1.0,1.0 $WR0:1.0,0.0,0.0 --WB $WB --mix_a 0.0,1.0,1.0 --mix_b 1.0 --qmix_a "$W0,0,0,$T0;1,1,1,0;1,1,1,0;0,0,0,0" 2>&1 | grep -v Warning | tail -n 12
ls -la /workspace/out/submission_${NAME}.zip $V 2>&1 | cut -c1-120
/venv/main/bin/python - <<PY
import numpy as np
z = np.load("$V/weights.npz")
for k in ("a_mix", "a_qmix", "b_mix", "a_dims", "a_wdims", "b_wdims"):
    if k in z.files: print(k, z[k].shape, np.round(z[k], 3).tolist())
print("per-regime output weights of the A-side WL nets:", [np.round(z["a_wf%d" % i][:4], 3).tolist() for i in range(len(z["a_wdims"]))])
print("per-regime output weights of the B-side WL nets:", [np.round(z["b_wf%d" % i][:4], 3).tolist() for i in range(len(z["b_wdims"]))])
PY
echo BUILD_DONE
