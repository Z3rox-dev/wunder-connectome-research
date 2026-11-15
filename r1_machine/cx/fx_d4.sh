#!/bin/bash
# Day queue 4 (11-15): IN-PERIOD replicas at kd 60 (valid-aware honest students STW5T_s96 / STW5GT_s96, r3 strong train-only specialist): does the high teacher weight cost anything
# on valid-period sequences when the net knows the period?  (kd 30 / 15 replicas exist: IP2_n / IP2_n15, IPG_n30 / IPG_n15.)  Judged on hold and V2 (V1 is in-sample for these nets).
. /workspace/cx/fx_pspec_lib.sh
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr)?.py|train.py) --name" | wc -l; }
waitslot() { sleep 7; while [ "$(ntr)" -ge 3 ]; do sleep 20; done; }
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
TQ=/dev/shm/tch/train_tchTQU.npy; RG80=rglru-H192-k4-c1536-g80; GLA=gla-H6-k8-d32-c1536-g60
ip() { n=$1; init=$2; cell=$3; kd=$4
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $cell $WT --mirror "" --kd $kd --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r3.npy --teacher $TQ --init $init --seed 96 --evals 1 > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
st D4_START
( waitslot; ip IP2_n60 runs_h/STW5T_s96.pt $RG80 60 ) &
sleep 60
( waitslot; ip IPG_n60 runs_h/STW5GT_s96.pt $GLA 60 ) &
wait
st D4_DONE
