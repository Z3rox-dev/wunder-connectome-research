#!/bin/bash
# w15 = 1.0 endpoint files (hold + V2 + V1) for fit-only twins; waits for the checkpoint of each name.   usage: fx_ro12.sh TAG "NAMES"
cd /workspace/cx; PY=/venv/main/bin/python; LOG=logs/fx_ro12_$1.log; : > $LOG; mkdir -p /dev/shm/ro_tmp
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
for n in $2; do
  until [ -s /dev/shm/pred/$n.npy ] && grep -q "SPEC_OK $n\|INFER_V1_DONE $n\|V1_ALREADY $n" logs/fx_spec.log logs/fx_v1lane.log 2>/dev/null; do sleep 15; done
  $PY patch_ro.py runs_x/$n.pt /dev/shm/ro_tmp/${n}_y10.pt W:3=1.0 | tail -1 >> $LOG
  $PY fx_infer_hold.py ${n}_y10=/dev/shm/ro_tmp/${n}_y10.pt >> $LOG 2>&1; $PY infer_w5.py ${n}_y10 /dev/shm/ro_tmp/${n}_y10.pt amp >> $LOG 2>&1; $PY infer_w5_v1.py ${n}_y10 /dev/shm/ro_tmp/${n}_y10.pt >> $LOG 2>&1; echo "OK $n $(date -u +%T)" >> $LOG
done
echo RO12_DONE >> $LOG
