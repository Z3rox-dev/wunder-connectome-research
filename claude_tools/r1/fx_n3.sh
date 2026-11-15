#!/bin/bash
# Night queue 3: takes the lane freed by lane A' of fx_n2.sh (marker N2_A_DONE).  In-period replicas on the valid-aware honest student STW5T_s96 (fit + V1 x3, teacher TQU):
#   IP2_n15 = r3 strong train-only specialist with kd 15  (does the low teacher weight cost on the valid period when the base knows that period?)
#   IP2_r2n = r2 mild train-only specialist               (does a train-only r2 specialist keep the valid period?)
#   IP2_n7  = r3 strong train-only, kd 7.5
. /workspace/cx/fx_pspec_lib.sh
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
RG80=rglru-H192-k4-c1536-g80; TQ=/dev/shm/tch/train_tchTQU.npy
inf2() { if grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ]; then $PY fx_infer_hold.py $1=runs_x/$1.pt >> $LOG 2>&1; $PY infer_w5.py $1 runs_x/$1.pt amp >> $LOG 2>&1; st "SPEC_OK $1"; else st "SPEC_FAIL $1"; fi; }
for i in $(seq 1 1200); do grep -q "N2_A_DONE" logs/fx_pspec.log && break; sleep 15; done
pst "N3_START"
ip() { n=$1; r=$2; ep=$3; lr=$4; kd=$5
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $RG80 $WT --mirror "" --kd $kd --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r$r.npy --teacher $TQ --init runs_h/STW5T_s96.pt --seed 96 --evals 1 > logs/$n.log 2>&1; inf2 $n; }
ip IP2_n15 3 4.0 0.0004 15
ip IP2_r2n 2 2.0 0.0002 30
ip IP2_n7 3 4.0 0.0004 7.5
pst "N3_DONE"
