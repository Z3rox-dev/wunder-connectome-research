#!/bin/bash
# endpoints of the r3 readout (w15 = 1.0; the default 0.4 files already exist) for the honest nets used to simulate a period-dependent readout: IP2_n15, IP2_n, SPV_kd15, SPVG_kd15
cd /workspace/cx; PY=/venv/main/bin/python; LOG=logs/fx_ro9.log; : > $LOG
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
for n in IP2_n15 SPV_kd15 SPVG_kd15 IP2_n; do
  $PY patch_ro.py runs_x/$n.pt runs_x/${n}_y10.pt W:3=1.0 | tail -1 >> $LOG
  $PY fx_infer_hold.py ${n}_y10=runs_x/${n}_y10.pt >> $LOG 2>&1; $PY infer_w5.py ${n}_y10 runs_x/${n}_y10.pt amp >> $LOG 2>&1; rm -f runs_x/${n}_y10.pt
done
echo RO9_DONE >> $LOG
