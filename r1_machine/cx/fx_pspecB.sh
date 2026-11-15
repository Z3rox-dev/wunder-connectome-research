#!/bin/bash
# production regime specialists of the nets of RT117 (agy's CT6 family): GLA r3 strong; mirrored s197 on r2 / r1; unmirrored s300 on r0 / r1.  Three fixed lanes, started after the twin sweep fx_spec6 has finished.
. /workspace/cx/fx_pspec_lib.sh
for i in $(seq 1 360); do grep -q "SPEC8_DONE" logs/fx_spec.log && break; sleep 20; done
D=audit_wl5/agyF; MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"; RG80=rglru-H192-k4-c1536-g80; RG60=rglru-H192-k4-c1536-g60; GLA=gla-H6-k8-d32-c1536-g60
pspecS() { n=$1; init=$2; r=$3; cell=$4; seed=$5; ep=$6; lr=$7; shift 7
  CX_VREG=$r $PY -u agy_exp/train_wlob5_vr.py --name $n --outdir /workspace/cx/runs_x --cell $cell $W5 "$@" --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid all --vrep 1 --subset data/all_r$r.npy --teacher $TSP --init $init --seed $seed --evals 1 > logs/$n.log 2>&1
  grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ] && pst "PSPEC_OK $n" || pst "PSPEC_FAIL $n"; }
pst PSPECB_START
( pspecS PW5GCT6F_s197_r3b runs_x/PW5GCT6F_s197.pt 3 $GLA 197 4.0 0.0004 --mirror "" ) &
sleep 40
( pspec PW5CT6MF_s197_r2 $D/PW5CT6MF_s197.pt 2 $RG80 197 2.0 $MIR; pspec PW5CT6MF_s197_r1 $D/PW5CT6MF_s197.pt 1 $RG80 197 3.0 $MIR ) &
sleep 40
( pspec PW5CT6F_s300_r0 $D/PW5CT6F_s300.pt 0 $RG60 300 3.0 --mirror ""; pspec PW5CT6F_s300_r1 $D/PW5CT6F_s300.pt 1 $RG60 300 3.0 --mirror "" ) &
wait
pst PSPECB_DONE
