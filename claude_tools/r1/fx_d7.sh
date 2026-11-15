#!/bin/bash
# Day queue 7 (11-15): where does the teacher-weight axis saturate on r3?  RG twins at kd 240 and kd 1000 (labels almost off), then GLA twin at kd 120.  Judged on hold and on all valid (next period).
. /workspace/cx/fx_pspec_lib.sh
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
RG80=rglru-H192-k4-c1536-g80; GLA=gla-H6-k8-d32-c1536-g60; T6=/workspace/tch_oof/ct6/train_tchCT6.npy
inf2() { if grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ]; then $PY fx_infer_hold.py $1=runs_x/$1.pt >> $LOG 2>&1; $PY infer_w5.py $1 runs_x/$1.pt amp >> $LOG 2>&1; $PY infer_w5_v1.py $1 runs_x/$1.pt >> $LOG 2>&1; st "SPEC_OK $1"; else st "SPEC_FAIL $1"; fi; }
tr3() { n=$1; init=$2; cell=$3; seed=$4; kd=$5; sub=$6; tch=$7
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $cell $WT --mirror "" --kd $kd --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset $sub --teacher $tch --init $init --seed $seed --evals 1 > logs/$n.log 2>&1; }
pst "D7_START"
( tr3 SPV_kd240 runs_x/STW5C6N_s96.pt $RG80 96 240 data/fit_r3.npy $T6; inf2 SPV_kd240; pst "D7_A_DONE" ) &
sleep 40
( tr3 SPV_kd1000 runs_x/STW5C6N_s96.pt $RG80 96 1000 data/fit_r3.npy $T6; inf2 SPV_kd1000; pst "D7_B_DONE" ) &
wait
pst "D7_DONE"
