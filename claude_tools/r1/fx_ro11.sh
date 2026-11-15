#!/bin/bash
# w15 = 1.0 endpoint files (hold + V2) for the honest GLA nets needed to simulate a state router between GLA versions on r3:
#   in-period replicas IPG_n7 / IPG_n10 / IPG_n30, twins SPVG_kd7 / SPG4_r3b (kd 30).  Patched checkpoints go to /dev/shm/ro_tmp (left there, 6 MB each).
# usage: fx_ro11.sh TAG "NAMES"
cd /workspace/cx; PY=/venv/main/bin/python; LOG=logs/fx_ro11_$1.log; : > $LOG; mkdir -p /dev/shm/ro_tmp
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
for n in $2; do
  $PY patch_ro.py runs_x/$n.pt /dev/shm/ro_tmp/${n}_y10.pt W:3=1.0 | tail -1 >> $LOG
  $PY fx_infer_hold.py ${n}_y10=/dev/shm/ro_tmp/${n}_y10.pt >> $LOG 2>&1; $PY infer_w5.py ${n}_y10 /dev/shm/ro_tmp/${n}_y10.pt amp >> $LOG 2>&1; echo "OK $n $(date -u +%T)" >> $LOG
done
echo RO11_DONE >> $LOG
