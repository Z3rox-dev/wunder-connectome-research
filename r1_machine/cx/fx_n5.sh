#!/bin/bash
# Night queue 5: kd 3.75 gives nothing over 7.5 on the RG twin (hold +10.2 +- 24 vs +12.2 +- 13) -> the GLA kd 3.75 production of fx_n4.sh is skipped;
# its lane runs the IN-PERIOD replica for the GLA instead: base = honest valid-aware GLA student STW5GT_s96 (fit + V1 x3, teacher TQU) -> r3 strong train-only specialists at kd 30 / 15 / 7.5.
. /workspace/cx/fx_pspec_lib.sh
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
TQ=/dev/shm/tch/train_tchTQU.npy; CELL=$($PY -c "import torch; print(torch.load('runs_h/STW5GT_s96.pt', weights_only=False, map_location='cpu')['cfg']['cell'])")
inf2() { if grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ]; then $PY fx_infer_hold.py $1=runs_x/$1.pt >> $LOG 2>&1; $PY infer_w5.py $1 runs_x/$1.pt amp >> $LOG 2>&1; st "SPEC_OK $1"; else st "SPEC_FAIL $1"; fi; }
for i in $(seq 1 600); do grep -q "PSPEC_OK PW5CT6_s96_r3y\|PSPEC_FAIL PW5CT6_s96_r3y" logs/fx_pspec.log && break; sleep 10; done
for i in $(seq 1 30); do p=$(ps -eo pid,args | awk '$0 ~ /train_wlob5.py --name PW5GCT4_s197_r3y/ && $0 !~ /awk/ {print $1}'); [ -n "$p" ] && { kill $p; break; }; sleep 4; done
sleep 20; pst "N5_START cell=$CELL"
$PY infer_w5.py STW5GT_s96 runs_h/STW5GT_s96.pt amp >> $LOG 2>&1
ip() { n=$1; kd=$2
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $CELL $WT --mirror "" --kd $kd --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r3.npy --teacher $TQ --init runs_h/STW5GT_s96.pt --seed 96 --evals 1 > logs/$n.log 2>&1; inf2 $n; }
ip IPG_n30 30; ip IPG_n15 15; ip IPG_n7 7.5
pst "N5_DONE"
