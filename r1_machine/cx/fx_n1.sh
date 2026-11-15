#!/bin/bash
# Night queue 11-14/15, "train period" direction.  Three fixed lanes (max 3 trainings on r1).
#  lane P1 (production): PW5CT6_s96_r3x (r3 strong, train-only, kd 7.5, from the pre-F net), then train-only MILD specialists of r2 / r1 / r0 (post-F nets, NO valid sequences): PW5CT4MF_s96_r2t / _r1t, PW5CT4F_s96_r0t
#  lane P2 (production): PW5GCT4_s197_r3x (kd 7.5)
#  lane T  (twins): mild specialists with / without the valid sequences of the regime (teacher SP6, hold judge) for r2, r1, r0; then r3 strong twins GLA kd 7.5, RG kd 3.75, RG kd 15 x 8 epochs (hold + V2)
. /workspace/cx/fx_pspec_lib.sh
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
RG80=rglru-H192-k4-c1536-g80; GLA=gla-H6-k8-d32-c1536-g60; MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
T6=/workspace/tch_oof/ct6/train_tchCT6.npy; D=audit_wl5/agyF
okp() { grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ] && pst "PSPEC_OK $1" || pst "PSPEC_FAIL $1"; }
pt() { n=$1; init=$2; cell=$3; seed=$4; kd=$5
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $cell $WT --mirror "" --kd $kd --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset data/all_r3.npy --teacher $TSP --init $init --seed $seed --evals 1 > logs/$n.log 2>&1; okp $n; }
pm() { n=$1; init=$2; r=$3; ep=$4; shift 4
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $RG80 $WT "$@" --kd 30 --odrop 0.03 --ema 0.98 --epochs $ep --lr 0.0002 --wd 0.01 --addvalid "" --vrep 0 --subset data/all_r$r.npy --teacher $TSP --init $init --seed 96 --evals 1 > logs/$n.log 2>&1; okp $n; }
inf2() { if grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ]; then $PY fx_infer_hold.py $1=runs_x/$1.pt >> $LOG 2>&1; [ "$2" = v2 ] && $PY infer_w5.py $1 runs_x/$1.pt amp >> $LOG 2>&1; st "SPEC_OK $1"; else st "SPEC_FAIL $1"; fi; }
ft3() { n=$1; init=$2; cell=$3; seed=$4; kd=$5; ep=$6
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $cell $WT --mirror "" --kd $kd --odrop 0.03 --ema 0.98 --epochs $ep --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r3.npy --teacher $T6 --init $init --seed $seed --evals 1 > logs/$n.log 2>&1; inf2 $n v2; }
fm() { n=$1; init=$2; r=$3; ep=$4; av=$5; shift 5
  if [ "$av" = v ]; then CX_VREG=$r $PY -u agy_exp/train_wlob5_vr.py --name $n --outdir /workspace/cx/runs_x --cell $RG80 $WT "$@" --kd 30 --odrop 0.03 --ema 0.98 --epochs $ep --lr 0.0002 --wd 0.01 --addvalid all --vrep 1 --subset data/fit_r$r.npy --teacher $TSP --init $init --seed 96 --evals 1 > logs/$n.log 2>&1
  else $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $RG80 $WT "$@" --kd 30 --odrop 0.03 --ema 0.98 --epochs $ep --lr 0.0002 --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r$r.npy --teacher $TSP --init $init --seed 96 --evals 1 > logs/$n.log 2>&1; fi; inf2 $n hold; }
st N1_START; pst "N1_START"
( pt PW5CT6_s96_r3x runs_x/PW5CT6_s96.pt $RG80 96 7.5
  pm PW5CT4MF_s96_r2t $D/PW5CT4MF_s96.pt 2 2.0 $MIR
  pm PW5CT4MF_s96_r1t $D/PW5CT4MF_s96.pt 1 3.0 $MIR
  pm PW5CT4F_s96_r0t $D/PW5CT4F_s96.pt 0 3.0 --mirror ""
  pst "N1_P1_DONE" ) &
sleep 45
( pt PW5GCT4_s197_r3x audit_wl5/PW5GCT4_s197.pt $GLA 197 7.5; pst "N1_P2_DONE" ) &
sleep 45
( fm MSP_r2n runs_x/STW5CT4MN_s96.pt 2 2.0 n $MIR; fm MSP_r2v runs_x/STW5CT4MN_s96.pt 2 2.0 v $MIR
  fm MSP_r1n runs_x/STW5CT4MN_s96.pt 1 3.0 n $MIR; fm MSP_r1v runs_x/STW5CT4MN_s96.pt 1 3.0 v $MIR
  fm MSP_r0n audit_wl5/STW5CT4N_s96.pt 0 3.0 n --mirror ""; fm MSP_r0v audit_wl5/STW5CT4N_s96.pt 0 3.0 v --mirror ""
  st N1_MILD_DONE
  ft3 SPVG_kd7 audit_wl5/STW5GCT4N_s197.pt $GLA 197 7.5 4.0
  ft3 SPV_kd4 runs_x/STW5C6N_s96.pt $RG80 96 3.75 4.0
  ft3 SPV_kd15e8 runs_x/STW5C6N_s96.pt $RG80 96 15 8.0
  st N1_T_DONE ) &
wait
st N1_DONE; pst "N1_DONE"
