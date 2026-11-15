#!/bin/bash
# production r3 specialists started from the nets BEFORE the F step (same strong recipe: 4 epochs, lr 4e-4, r3 train + r3 valid sequences, train teacher CT6 / valid teacher CT3F):
# candidate single block for 11-15 on top of RT172f (replica of the production order: F -> specialist is slightly below specialist without F on both judges).
. /workspace/cx/fx_pspec_lib.sh
pspecS() { n=$1; init=$2; r=$3; cell=$4; seed=$5; ep=$6; lr=$7; shift 7
  CX_VREG=$r $PY -u agy_exp/train_wlob5_vr.py --name $n --outdir /workspace/cx/runs_x --cell $cell $W5 "$@" --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid all --vrep 1 --subset data/all_r$r.npy --teacher $TSP --init $init --seed $seed --evals 1 > logs/$n.log 2>&1
  grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ] && pst "PSPEC_OK $n" || pst "PSPEC_FAIL $n"; }
pst PSPECE_START
( pspecS PW5CT6_s96_r3b runs_x/PW5CT6_s96.pt 3 rglru-H192-k4-c1536-g80 96 4.0 0.0004 --mirror "" ) &
sleep 40
( pspecS PW5GCT4_s197_r3b audit_wl5/PW5GCT4_s197.pt 3 gla-H6-k8-d32-c1536-g60 197 4.0 0.0004 --mirror "" ) &
wait
pst PSPECE_DONE
