#!/bin/bash
# Day queue 9 (11-15): confirmation twins for the kd 1000 production (start only when the production lanes are done): small regimes at kd 1000 (mild and strong), GLA r3 at kd 1000,
# RG r3 at kd 1000 with 8 epochs, minGRU r0 pair at kd 1000.  Judged on hold and on all valid (next period).  Up to 3 at a time.
. /workspace/cx/fx_pspec_lib.sh
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr|_vr2)?.py|train.py) --name" | wc -l; }
waitslot() { sleep 6; while [ "$(ntr)" -ge 3 ]; do sleep 12; done; }
until grep -q "PRODMG_DONE z" logs/fx_pspec.log && grep -q "PRODK_DONE z \[rg3 m2 m1\]" logs/fx_pspec.log && grep -q "PRODK_DONE z \[u1\]" logs/fx_pspec.log && grep -q "PRODK_DONE z \[gla3\]" logs/fx_pspec.log; do sleep 20; done
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
RG80=rglru-H192-k4-c1536-g80; GLA=gla-H6-k8-d32-c1536-g60; T6=/workspace/tch_oof/ct6/train_tchCT6.npy; T4=/workspace/tch_oof/ct4/train_tchCT4.npy; MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
inf2() { if grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ]; then $PY fx_infer_hold.py $1=runs_x/$1.pt >> $LOG 2>&1; $PY infer_w5.py $1 runs_x/$1.pt amp >> $LOG 2>&1; $PY infer_w5_v1.py $1 runs_x/$1.pt >> $LOG 2>&1; st "SPEC_OK $1"; else st "SPEC_FAIL $1"; fi; }
tw() { n=$1; init=$2; r=$3; cell=$4; tch=$5; ep=$6; lr=$7; kd=$8; shift 8
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $cell $WT "$@" --kd $kd --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r$r.npy --teacher $tch --init $init --seed 96 --evals 1 > logs/$n.log 2>&1; inf2 $n; }
st D9_START
( tw SPVG_kd1000 audit_wl5/STW5GCT4N_s197.pt 3 $GLA $T6 4.0 0.0004 1000 --mirror "" ) &
sleep 30
( tw SPV_kd1000e8 runs_x/STW5C6N_s96.pt 3 $RG80 $T6 8.0 0.0004 1000 --mirror "" ) &
sleep 30
( tw SPC4_r0_kd1000 audit_wl5/STW5CT4N_s96.pt 0 $RG80 $T4 3.0 0.0002 1000 --mirror ""
  tw SPC4_r0_s1000 audit_wl5/STW5CT4N_s96.pt 0 $RG80 $T4 4.0 0.0004 1000 --mirror ""
  tw SPC4M_r1_kd1000 runs_x/STW5CT4MN_s96.pt 1 $RG80 $T4 3.0 0.0002 1000 $MIR
  tw SPC4M_r2_kd1000 runs_x/STW5CT4MN_s96.pt 2 $RG80 $T4 2.0 0.0002 1000 $MIR
  tw SPC4M_r2_s1000 runs_x/STW5CT4MN_s96.pt 2 $RG80 $T4 4.0 0.0004 1000 $MIR
  tw SPC4M_r1_s1000 runs_x/STW5CT4MN_s96.pt 1 $RG80 $T4 4.0 0.0004 1000 $MIR ) &
wait
st D9_DONE
