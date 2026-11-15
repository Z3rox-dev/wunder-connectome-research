#!/bin/bash
# production r3 specialists with a chosen strength and seed: usage fx_pspec4.sh TAG EPOCHS LR "RGSEEDS" "GLASEEDS"      names PW5CT6F_s96_r3<TAG>[_sSEED], PW5GCT4F_s197_r3<TAG>[_sSEED]
. /workspace/cx/fx_pspec_lib.sh
D=audit_wl5/agyF; TAG=$1; EP=$2; LR=$3; RGS=$4; GLS=$5
pspecS() { n=$1; init=$2; r=$3; cell=$4; seed=$5; ep=$6; lr=$7; shift 7
  CX_VREG=$r $PY -u agy_exp/train_wlob5_vr.py --name $n --outdir /workspace/cx/runs_x --cell $cell $W5 "$@" --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid all --vrep 1 --subset data/all_r$r.npy --teacher $TSP --init $init --seed $seed --evals 1 > logs/$n.log 2>&1
  grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ] && pst "PSPEC_OK $n" || pst "PSPEC_FAIL $n"; }
pst "PSPEC4_START $TAG $EP $LR rg[$RGS] gla[$GLS]"
for s in $RGS; do sfx=$([ "$s" = 96 ] && echo "" || echo "_s$s"); ( waitslot; pspecS PW5CT6F_s96_r3${TAG}${sfx} runs_x/PW5CT6F_s96.pt 3 rglru-H192-k4-c1536-g80 $s $EP $LR --mirror "" ) & sleep 50; done
for s in $GLS; do sfx=$([ "$s" = 197 ] && echo "" || echo "_s$s"); ( waitslot; pspecS PW5GCT4F_s197_r3${TAG}${sfx} $D/PW5GCT4F_s197.pt 3 gla-H6-k8-d32-c1536-g60 $s $EP $LR --mirror "" ) & sleep 50; done
wait
pst "PSPEC4_DONE $TAG"
