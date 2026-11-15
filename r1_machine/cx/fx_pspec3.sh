#!/bin/bash
# production r3 specialists, STRONGER setting (4 epochs, lr 4e-4: twin r3 +15.7 hold / +12.6 V2 against +6.3 / +6.8 of the mild one): RG and GLA
. /workspace/cx/fx_pspec_lib.sh
D=audit_wl5/agyF
pspecS() { n=$1; init=$2; r=$3; cell=$4; seed=$5; ep=$6; lr=$7; shift 7
  CX_VREG=$r $PY -u agy_exp/train_wlob5_vr.py --name $n --outdir /workspace/cx/runs_x --cell $cell $W5 "$@" --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid all --vrep 1 --subset data/all_r$r.npy --teacher $TSP --init $init --seed $seed --evals 1 > logs/$n.log 2>&1
  grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ] && pst "PSPEC_OK $n" || pst "PSPEC_FAIL $n"; }
pst PSPEC3_START
( pspecS PW5CT6F_s96_r3b runs_x/PW5CT6F_s96.pt 3 rglru-H192-k4-c1536-g80 96 4.0 0.0004 --mirror "" ) &
sleep 30
( pspecS PW5GCT4F_s197_r3b $D/PW5GCT4F_s197.pt 3 gla-H6-k8-d32-c1536-g60 197 4.0 0.0004 --mirror "" ) &
wait
pst PSPEC3_DONE
