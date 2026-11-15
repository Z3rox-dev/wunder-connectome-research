#!/bin/bash
# In-period replica for the GLA at kd 10 (valid-aware GLA student STW5GT_s96, r3 strong train-only specialist) -> completes the GLA axis 30 / 15 / 10 / 7.5
. /workspace/cx/fx_pspec_lib.sh
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
TQ=/dev/shm/tch/train_tchTQU.npy; GLA=gla-H6-k8-d32-c1536-g60; n=IPG_n10
$PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $GLA $WT --mirror "" --kd 10 --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r3.npy --teacher $TQ --init runs_h/STW5GT_s96.pt --seed 96 --evals 1 > logs/$n.log 2>&1
if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi
pst "N7_DONE"
