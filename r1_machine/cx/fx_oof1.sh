#!/bin/bash
# r1, 11-13 night: CROSS-FITTED label-only teacher on the train period.
#   members (labels only, agy's Gate-1 recipe, mirrored, 7 epochs) trained on one random half of fit and predicting the other half (2-view):
#     L5RA_s300 / L5RB_s300 (RG-LRU g40),  L5GA_s300 / L5GB_s300 (GLA g40)
#   teachers: OQ1 = 0.5 TQU + 0.5 OOF(RG);  OQ2 = 0.5 TQU + 0.5 OOF(RG + GLA);  OQ3 = OOF(RG + GLA) alone
#   students (reference recipe of STW5N_s96: kd 30, fit only, no valid, seed 96): STW5OQ1_s96, STW5OQ2_s96, STW5OQ3_s96 -> clean hold judge
# never more than 3 trainings on the GPU
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_oof1.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
mkdir -p /workspace/tch_oof
$PY fx_mkfolds.py >> $LOG 2>&1
G="--um_var 3 --hzt 4,16,64,256 --hzg 1.0 --epochs 7.0 --addvalid \"\" --vrep 0 --kd 0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --evals 1 --save_all_evals 0 --outdir /workspace/cx/runs_x"
mem() { n=$1; cell=$2; fold=$3; other=$4
  eval "$PY -u agy_exp/train_wlob5.py --name $n --cell $cell $G --subset data/fold_$fold.npy --seed 300" > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_tr.py $n runs_x/$n.pt data/fold_$other.npy 1 > logs/fx_oof_inf_$n.log 2>&1; grep -q "^INFER_TR_DONE" logs/fx_oof_inf_$n.log && st "OOF_MEMBER_OK $n" || st "OOF_MEMBER_FAIL $n (inference)"; else st "OOF_MEMBER_FAIL $n"; fi; }
B="--cell rglru-H192-k4-c1536-g80 --layers 3 --hid 192 --epochs 8.0 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0 --mirror \"\" --odrop 0.04 --ema 0.995 --wd 0.015 --seed 96 --evals 1 --outdir /workspace/cx/runs_x --kd 30 --addvalid \"\" --vrep 0"
stu() { n=$1; t=$2
  eval "$PY -u agy_exp/train_wlob5.py --name $n $B --teacher /workspace/tch_oof/train_tch$t.npy" > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; st "OOF_STUDENT_OK $n"; else st "OOF_STUDENT_FAIL $n"; fi; }
st OOF1_START
( mem L5RA_s300 rglru-H192-k4-c1536-g40 a b ) & PA=$!
sleep 30
( mem L5RB_s300 rglru-H192-k4-c1536-g40 b a ) & PB=$!
sleep 30
( mem L5GA_s300 gla-H6-k8-d32-c1536-g40 a b; mem L5GB_s300 gla-H6-k8-d32-c1536-g40 b a ) & PG=$!
wait $PA $PB
if grep -q "OOF_MEMBER_OK L5RA_s300" $LOG && grep -q "OOF_MEMBER_OK L5RB_s300" $LOG; then
  $PY fx_mkteacher.py OQ1 0.5 L5RA_s300 L5RB_s300 >> $LOG 2>&1
  ( stu STW5OQ1_s96 OQ1 ) & P1=$!
else st "OOF1_NOTE RG members failed, no OQ1"; P1=""; fi
wait $PG
if grep -q "OOF_MEMBER_OK L5GA_s300" $LOG && grep -q "OOF_MEMBER_OK L5GB_s300" $LOG && grep -q "OOF_MEMBER_OK L5RB_s300" $LOG; then
  $PY fx_mkteacher.py OQ2 0.5 L5RA_s300 L5RB_s300 L5GA_s300 L5GB_s300 >> $LOG 2>&1
  $PY fx_mkteacher.py OQ3 0.0 L5RA_s300 L5RB_s300 L5GA_s300 L5GB_s300 >> $LOG 2>&1
  ( stu STW5OQ2_s96 OQ2 ) & P2=$!
  sleep 30
  ( stu STW5OQ3_s96 OQ3 ) & P3=$!
fi
wait
$PY fx_hj.py T_STW5N_s96 T_STW5T_s96 T_STW5OQ1_s96 T_STW5OQ2_s96 T_STW5OQ3_s96 > logs/fx_oof1_hj.log 2>&1
st OOF1_DONE
