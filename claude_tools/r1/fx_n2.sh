#!/bin/bash
# Night queue 2 (11-14/15).  Takes over the two production lanes of fx_n1.sh when they finish (never more than 3 trainings).
#  lane B' (after N1_P2_DONE): IN-PERIOD replica of the "train-only" question on a net that KNOWS the valid period:
#      base = honest student STW5T_s96 (fit + V1 x3, teacher TQU, V2 never seen) -> r3 strong specialist on fit_r3 only (IP2_n)  vs  on fit_r3 + V1_r3 (IP2_v); judged on V2 (in period) and hold.
#      then RG r3 twin with corr-loss weight 3 (SPV_wcw3).
#  lane A' (after N1_P1_DONE): train-only MILD specialists of RT117's own r1 / r2 net: PW5CT6MF_s197_r2t / _r1t
. /workspace/cx/fx_pspec_lib.sh
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
RG80=rglru-H192-k4-c1536-g80; MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"; TQ=/dev/shm/tch/train_tchTQU.npy; T6=/workspace/tch_oof/ct6/train_tchCT6.npy; D=audit_wl5/agyF
okp() { grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ] && pst "PSPEC_OK $1" || pst "PSPEC_FAIL $1"; }
inf2() { if grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ]; then $PY fx_infer_hold.py $1=runs_x/$1.pt >> $LOG 2>&1; $PY infer_w5.py $1 runs_x/$1.pt amp >> $LOG 2>&1; st "SPEC_OK $1"; else st "SPEC_FAIL $1"; fi; }
waitmark() { for i in $(seq 1 1200); do grep -q "$1" logs/fx_pspec.log && break; sleep 15; done; }
pst "N2_START"
( waitmark N1_P2_DONE
  $PY infer_w5.py STW5T_s96 runs_h/STW5T_s96.pt amp >> $LOG 2>&1
  $PY -u agy_exp/train_wlob5.py --name IP2_n --outdir /workspace/cx/runs_x --cell $RG80 $WT --mirror "" --kd 30 --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r3.npy --teacher $TQ --init runs_h/STW5T_s96.pt --seed 96 --evals 1 > logs/IP2_n.log 2>&1; inf2 IP2_n
  CX_VREG=3 $PY -u agy_exp/train_wlob5_vr.py --name IP2_v --outdir /workspace/cx/runs_x --cell $RG80 $WT --mirror "" --kd 30 --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid v1 --vrep 1 --subset data/fit_r3.npy --teacher $TQ --init runs_h/STW5T_s96.pt --seed 96 --evals 1 > logs/IP2_v.log 2>&1; inf2 IP2_v
  st IP2_DONE
  $PY -u agy_exp/train_wlob5.py --name SPV_wcw3 --outdir /workspace/cx/runs_x --cell $RG80 $WT --mirror "" --kd 30 --wcw 3.0 --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r3.npy --teacher $T6 --init runs_x/STW5C6N_s96.pt --seed 96 --evals 1 > logs/SPV_wcw3.log 2>&1; inf2 SPV_wcw3
  pst "N2_B_DONE" ) &
( waitmark N1_P1_DONE
  pm() { n=$1; init=$2; r=$3; ep=$4; seed=$5; shift 5
    $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $RG80 $WT "$@" --kd 30 --odrop 0.03 --ema 0.98 --epochs $ep --lr 0.0002 --wd 0.01 --addvalid "" --vrep 0 --subset data/all_r$r.npy --teacher $TSP --init $init --seed $seed --evals 1 > logs/$n.log 2>&1; okp $n; }
  pm PW5CT6MF_s197_r2t $D/PW5CT6MF_s197.pt 2 2.0 197 $MIR
  pm PW5CT6MF_s197_r1t $D/PW5CT6MF_s197.pt 1 3.0 197 $MIR
  pst "N2_A_DONE" ) &
wait
pst "N2_DONE"
