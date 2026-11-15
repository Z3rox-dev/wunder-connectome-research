#!/bin/bash
# readout of the label-only net WLOB5ST_s300 inside the pair with the distilled student (clean hold): w15 per regime
cd /workspace/cx; PY=/venv/main/bin/python
export CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1 OMP_NUM_THREADS=4
L=audit_wl5/WLOB5ST_s300.pt
$PY patch_ro.py $L runs_x/L5_w10.pt W:0=1.0 W:1=1.0 W:2=1.0 W:3=1.0 | tail -n 3
$PY patch_ro.py $L runs_x/L5_w05.pt W:0=0.5 W:1=0.5 W:2=0.5 W:3=0.5 | tail -n 1
$PY patch_ro.py $L runs_x/L5_w00.pt W:0=0.0 W:1=0.0 W:2=0.0 W:3=0.0 | tail -n 1
$PY fx_infer_hold.py L5_w10=runs_x/L5_w10.pt L5_w05=runs_x/L5_w05.pt L5_w00=runs_x/L5_w00.pt 2>&1 | tail -n 4
echo "=== label-only net alone, readout variants"
$PY fx_hj.py T_WLOB5ST_s300 T_L5_w10 T_L5_w05 T_L5_w00 2>&1 | grep -A8 "global hold" | cut -c1-260
echo "=== r3: student (w15=1) + label net variants; reference = student w15=1 alone"
$PY fx_hj.py T_RO_W3_1.0 P_def=T_RO_W3_1.0:0.5+T_WLOB5ST_s300:0.5 P_w10=T_RO_W3_1.0:0.5+T_L5_w10:0.5 P_w05=T_RO_W3_1.0:0.5+T_L5_w05:0.5 P_w00=T_RO_W3_1.0:0.5+T_L5_w00:0.5 2>&1 | grep -A8 "global hold" | grep "global hold\|r3 " | cut -c1-260
echo "=== r1: student (w15=0) + label net variants; reference = student w15=0 alone"
$PY fx_hj.py T_RO_W1_0.0 P_def=T_RO_W1_0.0:0.5+T_WLOB5ST_s300:0.5 P_w10=T_RO_W1_0.0:0.5+T_L5_w10:0.5 P_w05=T_RO_W1_0.0:0.5+T_L5_w05:0.5 P_w00=T_RO_W1_0.0:0.5+T_L5_w00:0.5 2>&1 | grep -A8 "global hold" | grep "r1 " | cut -c1-260
echo "=== r2: student (w15=0) + label net variants; reference = student w15=0 alone"
$PY fx_hj.py T_RO_W2_0.0 P_def=T_RO_W2_0.0:0.5+T_WLOB5ST_s300:0.5 P_w10=T_RO_W2_0.0:0.5+T_L5_w10:0.5 P_w05=T_RO_W2_0.0:0.5+T_L5_w05:0.5 P_w00=T_RO_W2_0.0:0.5+T_L5_w00:0.5 2>&1 | grep -A8 "global hold" | grep "r2 " | cut -c1-260
echo LAB1_DONE
