#!/bin/bash
# Night queue 6: intermediate rung kd 10 on r3 (between 15 and 7.5).  Replaces the low-value tail of fx_n4.sh (IP2_n4, SPV_kd2: the kd 3.75 line is closed).
#  lane A (after SPEC_OK SPVG_kd4): PRODUCTION train-only kd 10 from the pre-F nets: PW5CT6_s96_r3m, PW5GCT4_s197_r3m
#  lane T (after N1_T_DONE):        twins SPV_kd10 (RG), SPVG_kd10 (GLA); in-period replica IP2_n10
. /workspace/cx/fx_pspec_lib.sh
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
RG80=rglru-H192-k4-c1536-g80; GLA=gla-H6-k8-d32-c1536-g60; T6=/workspace/tch_oof/ct6/train_tchCT6.npy; TQ=/dev/shm/tch/train_tchTQU.npy
okp() { grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ] && pst "PSPEC_OK $1" || pst "PSPEC_FAIL $1"; }
inf2() { if grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ]; then $PY fx_infer_hold.py $1=runs_x/$1.pt >> $LOG 2>&1; $PY infer_w5.py $1 runs_x/$1.pt amp >> $LOG 2>&1; st "SPEC_OK $1"; else st "SPEC_FAIL $1"; fi; }
tr3() { n=$1; init=$2; cell=$3; seed=$4; kd=$5; sub=$6; tch=$7
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $cell $WT --mirror "" --kd $kd --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset $sub --teacher $tch --init $init --seed $seed --evals 1 > logs/$n.log 2>&1; }
pst "N6_START"
( for i in $(seq 1 600); do grep -q "SPEC_OK SPVG_kd4\|SPEC_FAIL SPVG_kd4" $LOG && break; sleep 10; done
  for p in $(pgrep -f "fx_n4.sh"); do kill $p 2>/dev/null; done; sleep 3
  for nm in IP2_n4 SPV_kd2; do p=$(ps -eo pid,args | awk -v n="--name $nm " '$0 ~ /train_wlob5.py/ && index($0, n) && $0 !~ /awk/ {print $1}'); [ -n "$p" ] && kill $p; done; sleep 15
  tr3 PW5CT6_s96_r3m runs_x/PW5CT6_s96.pt $RG80 96 10 data/all_r3.npy $TSP; okp PW5CT6_s96_r3m
  tr3 PW5GCT4_s197_r3m audit_wl5/PW5GCT4_s197.pt $GLA 197 10 data/all_r3.npy $TSP; okp PW5GCT4_s197_r3m
  pst "N6_A_DONE" ) &
( for i in $(seq 1 600); do grep -q "N1_T_DONE" $LOG && break; sleep 10; done
  tr3 SPV_kd10 runs_x/STW5C6N_s96.pt $RG80 96 10 data/fit_r3.npy $T6; inf2 SPV_kd10
  tr3 SPVG_kd10 audit_wl5/STW5GCT4N_s197.pt $GLA 197 10 data/fit_r3.npy $T6; inf2 SPVG_kd10
  tr3 IP2_n10 runs_h/STW5T_s96.pt $RG80 96 10 data/fit_r3.npy $TQ; inf2 IP2_n10
  pst "N6_T_DONE" ) &
wait
pst "N6_DONE"
