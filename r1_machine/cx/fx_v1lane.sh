#!/bin/bash
# V1 predictions for the existing fit-only twins (next-period judge on all valid sequences); one net at a time
cd /workspace/cx; PY=/venv/main/bin/python; export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
for n in SPC6_r3b SPV_kd60 SPV_kd15 SPG4_r3b SPVG_kd15 SPV_kd7 SPVG_kd7 STW5C6N_s96 STW5GCT4N_s197 SPC4M_r2 SPC4M_r2_kd15 SPC4M_r1 SPC4M_r1_kd15 SPC4_r0 SPC4_r0_kd15 STW5CT4MN_s96 STW5CT4N_s96; do
  f=runs_x/$n.pt; [ -s $f ] || f=audit_wl5/$n.pt; [ -s $f ] || f=runs_h/$n.pt
  if [ -s $f ] && [ -s /dev/shm/pred/$n.npy ]; then $PY infer_w5_v1.py $n $f >> logs/fx_v1lane.log 2>&1; else echo "MISSING $n" >> logs/fx_v1lane.log; fi
done
echo V1LANE_DONE >> logs/fx_v1lane.log
