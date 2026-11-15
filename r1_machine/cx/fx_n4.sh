#!/bin/bash
# Night queue 4: the teacher-weight axis below 7.5 on r3 (hold keeps rising: pair kd 30 -> 15 -> 7.5 = 0 / +11.2 / +23.2).
#  lane B'' (after N2_B_DONE): PRODUCTION kd 3.75, train-only, from the pre-F nets: PW5CT6_s96_r3y, PW5GCT4_s197_r3y
#  lane A''' (after N3_DONE):  twins GLA kd 3.75 (SPVG_kd4), RG kd 1.9 (SPV_kd2); in-period replica kd 3.75 on the valid-aware student (IP2_n4)
. /workspace/cx/fx_pspec_lib.sh
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
RG80=rglru-H192-k4-c1536-g80; GLA=gla-H6-k8-d32-c1536-g60; T6=/workspace/tch_oof/ct6/train_tchCT6.npy; TQ=/dev/shm/tch/train_tchTQU.npy
okp() { grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ] && pst "PSPEC_OK $1" || pst "PSPEC_FAIL $1"; }
inf2() { if grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ]; then $PY fx_infer_hold.py $1=runs_x/$1.pt >> $LOG 2>&1; $PY infer_w5.py $1 runs_x/$1.pt amp >> $LOG 2>&1; st "SPEC_OK $1"; else st "SPEC_FAIL $1"; fi; }
waitmark() { for i in $(seq 1 1200); do grep -q "$1" logs/fx_pspec.log && break; sleep 15; done; }
tr3() { n=$1; init=$2; cell=$3; seed=$4; kd=$5; sub=$6; tch=$7
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $cell $WT --mirror "" --kd $kd --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset $sub --teacher $tch --init $init --seed $seed --evals 1 > logs/$n.log 2>&1; }
pst "N4_START"
( waitmark N2_B_DONE
  tr3 PW5CT6_s96_r3y runs_x/PW5CT6_s96.pt $RG80 96 3.75 data/all_r3.npy $TSP; okp PW5CT6_s96_r3y
  tr3 PW5GCT4_s197_r3y audit_wl5/PW5GCT4_s197.pt $GLA 197 3.75 data/all_r3.npy $TSP; okp PW5GCT4_s197_r3y
  pst "N4_B_DONE" ) &
( waitmark N3_DONE
  tr3 SPVG_kd4 audit_wl5/STW5GCT4N_s197.pt $GLA 197 3.75 data/fit_r3.npy $T6; inf2 SPVG_kd4
  tr3 IP2_n4 runs_h/STW5T_s96.pt $RG80 96 3.75 data/fit_r3.npy $TQ; inf2 IP2_n4
  tr3 SPV_kd2 runs_x/STW5C6N_s96.pt $RG80 96 1.9 data/fit_r3.npy $T6; inf2 SPV_kd2
  pst "N4_A_DONE" ) &
wait
pst "N4_DONE"
