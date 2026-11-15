#!/bin/bash
# continuation of fx_oof1.sh (its main shell is stopped; its member chain L5GA -> L5GB and the student STW5OQ1_s96 keep running by themselves)
#   IQ1 = 0.3 TQU + 0.7 WLOB5ST_s300 (2 views) predicted on the fit pieces it was trained on = the CT3 kind of teacher (labels-only member IN-SAMPLE), honest twin
#   OQ2 = 0.5 TQU + 0.5 OOF(RG + GLA half-data members)
# students STW5IQ1_s96, STW5OQ2_s96: recipe of STW5N_s96 (kd 30, fit only, seed 96).  Never more than 3 trainings on the GPU.
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_oof1.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
B="--cell rglru-H192-k4-c1536-g80 --layers 3 --hid 192 --epochs 8.0 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0 --mirror \"\" --odrop 0.04 --ema 0.995 --wd 0.015 --seed 96 --evals 1 --outdir /workspace/cx/runs_x --kd 30 --addvalid \"\" --vrep 0"
stu() { n=$1; t=$2
  eval "$PY -u agy_exp/train_wlob5.py --name $n $B --teacher /workspace/tch_oof/train_tch$t.npy" > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; st "OOF_STUDENT_OK $n"; else st "OOF_STUDENT_FAIL $n"; fi; }
ntr() { ps -eo args | grep -c "[t]rain_wlob5.py --name"; }
waitslot() { while [ "$(ntr)" -ge 3 ]; do sleep 30; done; }
st OOF2_START
$PY -c "import numpy as np, sys; sys.path.insert(0, '/workspace/cx'); from common import splits; np.save('/workspace/cx/data/fit_all.npy', splits()['fit'])"
$PY fx_infer_tr.py L5F_s300 audit_wl5/WLOB5ST_s300.pt data/fit_all.npy 1 > logs/fx_oof_inf_L5F_s300.log 2>&1
if grep -q "^INFER_TR_DONE" logs/fx_oof_inf_L5F_s300.log; then
  $PY fx_mkteacher.py IQ1 0.3 L5F_s300 >> $LOG 2>&1
  waitslot; ( stu STW5IQ1_s96 IQ1 ) &
  sleep 90
else st "OOF2_NOTE in-sample inference failed"; fi
until grep -q "OOF_MEMBER_OK L5GB_s300\|OOF_MEMBER_FAIL L5G" $LOG; do sleep 30; done
if grep -q "OOF_MEMBER_OK L5GB_s300" $LOG && grep -q "OOF_MEMBER_OK L5GA_s300" $LOG; then
  $PY fx_mkteacher.py OQ2 0.5 L5RA_s300 L5RB_s300 L5GA_s300 L5GB_s300 >> $LOG 2>&1
  waitslot; ( stu STW5OQ2_s96 OQ2 ) &
else st "OOF2_NOTE GLA members failed, no OQ2"; fi
wait
st OOF2_DONE
