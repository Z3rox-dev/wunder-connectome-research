#!/bin/bash
# after the twin queues: remaining production specialists of the RT117 family (GLA with teacher CT6 on r3, strong; unmirrored s300 on r1)
. /workspace/cx/fx_pspec_lib.sh
for i in $(seq 1 720); do grep -q "SPEC8_DONE" logs/fx_spec.log && break; sleep 20; done
D=audit_wl5/agyF
pspecS() { n=$1; init=$2; r=$3; cell=$4; seed=$5; ep=$6; lr=$7; shift 7
  CX_VREG=$r $PY -u agy_exp/train_wlob5_vr.py --name $n --outdir /workspace/cx/runs_x --cell $cell $W5 "$@" --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid all --vrep 1 --subset data/all_r$r.npy --teacher $TSP --init $init --seed $seed --evals 1 > logs/$n.log 2>&1
  grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ] && pst "PSPEC_OK $n" || pst "PSPEC_FAIL $n"; }
pst PSPECD_START
( pspecS PW5GCT6F_s197_r3b runs_x/PW5GCT6F_s197.pt 3 gla-H6-k8-d32-c1536-g60 197 4.0 0.0004 --mirror "" ) &
sleep 40
( pspec PW5CT6F_s300_r1 $D/PW5CT6F_s300.pt 1 rglru-H192-k4-c1536-g60 300 3.0 --mirror "" ) &
wait
pst PSPECD_DONE
