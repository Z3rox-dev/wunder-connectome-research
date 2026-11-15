#!/bin/bash
# Day queue 1 (11-15): the teacher-weight axis ABOVE 30 on r3 ("next period" direction: twins on V2 gain with kd 60 in every sub-market).
#  lane A: PRODUCTION RG kd 60 (train-only, from the pre-F net) -> twin RG kd 120
#  lane B: PRODUCTION GLA kd 60 -> twin GLA kd 120
#  lane C: twin GLA kd 60 -> V1 predictions for the existing fit-only twins (next-period judge on all 697 valid r3 sequences)
. /workspace/cx/fx_pspec_lib.sh
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
RG80=rglru-H192-k4-c1536-g80; GLA=gla-H6-k8-d32-c1536-g60; T6=/workspace/tch_oof/ct6/train_tchCT6.npy
okp() { grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ] && pst "PSPEC_OK $1" || pst "PSPEC_FAIL $1"; }
inf2() { if grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ]; then $PY fx_infer_hold.py $1=runs_x/$1.pt >> $LOG 2>&1; $PY infer_w5.py $1 runs_x/$1.pt amp >> $LOG 2>&1; $PY infer_w5_v1.py $1 runs_x/$1.pt >> $LOG 2>&1; st "SPEC_OK $1"; else st "SPEC_FAIL $1"; fi; }
tr3() { n=$1; init=$2; cell=$3; seed=$4; kd=$5; sub=$6; tch=$7
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $cell $WT --mirror "" --kd $kd --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset $sub --teacher $tch --init $init --seed $seed --evals 1 > logs/$n.log 2>&1; }
pst "D1_START"
( tr3 PW5CT6_s96_r3u runs_x/PW5CT6_s96.pt $RG80 96 60 data/all_r3.npy $TSP; okp PW5CT6_s96_r3u
  tr3 SPV_kd120 runs_x/STW5C6N_s96.pt $RG80 96 120 data/fit_r3.npy $T6; inf2 SPV_kd120; pst "D1_A_DONE" ) &
sleep 40
( tr3 PW5GCT4_s197_r3u audit_wl5/PW5GCT4_s197.pt $GLA 197 60 data/all_r3.npy $TSP; okp PW5GCT4_s197_r3u
  tr3 SPVG_kd120 audit_wl5/STW5GCT4N_s197.pt $GLA 197 120 data/fit_r3.npy $T6; inf2 SPVG_kd120; pst "D1_B_DONE" ) &
sleep 40
( tr3 SPVG_kd60 audit_wl5/STW5GCT4N_s197.pt $GLA 197 60 data/fit_r3.npy $T6; inf2 SPVG_kd60
  for n in SPC6_r3b SPV_kd60 SPV_kd15 SPG4_r3b SPVG_kd15 SPV_kd7 SPVG_kd7 STW5C6N_s96 STW5GCT4N_s197; do
    case $n in STW5GCT4N_s197) f=audit_wl5/$n.pt;; *) f=runs_x/$n.pt;; esac
    [ -s $f ] && $PY infer_w5_v1.py $n $f >> $LOG 2>&1
  done; pst "D1_C_DONE" ) &
wait
pst "D1_DONE"
