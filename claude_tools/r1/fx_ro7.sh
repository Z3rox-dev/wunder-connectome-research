#!/bin/bash
# readout weight (w15) on r3 for the low-teacher-weight specialist twins: kd 7.5 pair (SPV_kd7 + SPVG_kd7) and kd 15 pair, w15 in {0.5, 0.68, 0.85, 1.0}; hold + V2 predictions
cd /workspace/cx; PY=/venv/main/bin/python; LOG=logs/fx_ro7.log; : > $LOG
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
for w in 0.5 0.68 0.85 1.0; do t=$(echo $w | tr -d .)
  for n in SPV_kd7 SPVG_kd7 SPV_kd15 SPVG_kd15; do
    $PY patch_ro.py runs_x/$n.pt runs_x/${n}_y$t.pt W:3=$w | tail -1 >> $LOG
    $PY fx_infer_hold.py ${n}_y$t=runs_x/${n}_y$t.pt >> $LOG 2>&1; $PY infer_w5.py ${n}_y$t runs_x/${n}_y$t.pt amp >> $LOG 2>&1; rm -f runs_x/${n}_y$t.pt
  done
done
echo RO7_DONE >> $LOG
