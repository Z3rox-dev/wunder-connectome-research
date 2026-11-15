#!/bin/bash
# PRODUCTION regime specialists, train-only, chosen teacher weight AND chosen strength (epochs, lr) for every job.
# (fx_prodk3 = fx_prodk2 + optional start checkpoints through env I_RG3 I_GLA3 I_M2 I_M1 I_P0 I_U1: continue an already specialised net)
# usage: fx_prodk3.sh KD TAG EPOCHS LR "JOBS"    JOBS out of: rg3 gla3 m2 m1 p0 u1   (names as in fx_prodk.sh with the given TAG; one after the other, each waits for a free slot)
. /workspace/cx/fx_pspec_lib.sh
KD=$1; TAG=$2; EP=$3; LR=$4; JOBS=$5; D=audit_wl5/agyF; MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"; RG80=rglru-H192-k4-c1536-g80; RG60=rglru-H192-k4-c1536-g60; GLA=gla-H6-k8-d32-c1536-g60
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr|_vr2)?.py|train.py) --name" | wc -l; }
LOCK=/tmp/fx_slot.lock
waitslot() { while true; do exec 9>$LOCK; flock 9; if [ "$(ntr)" -lt 3 ]; then return; fi; flock -u 9; sleep 10; done; }
okp() { grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ] && pst "PSPEC_OK $1" || pst "PSPEC_FAIL $1"; }
pk() { n=$1; init=$2; r=$3; cell=$4; seed=$5; shift 5
  [ -s $init ] || { pst "PSPEC_FAIL $n (missing $init)"; return; }
  waitslot
  ( $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $cell $WT "$@" --kd $KD --odrop 0.03 --ema 0.98 --epochs $EP --lr $LR --wd 0.01 --addvalid "" --vrep 0 --subset data/all_r$r.npy --teacher $TSP --init $init --seed $seed --evals 1 > logs/$n.log 2>&1 ) 9>&- &
  sleep 20; flock -u 9; wait; okp $n; }
pst "PRODK3_START kd $KD tag $TAG ep $EP lr $LR jobs [$JOBS]"
for j in $JOBS; do case $j in
  rg3)  pk PW5CT6_s96_r3$TAG ${I_RG3:-runs_x/PW5CT6_s96.pt} 3 $RG80 96 --mirror "";;
  gla3) pk PW5GCT4_s197_r3$TAG ${I_GLA3:-audit_wl5/PW5GCT4_s197.pt} 3 $GLA 197 --mirror "";;
  m2)   pk PW5CT4MF_s96_r2$TAG ${I_M2:-$D/PW5CT4MF_s96.pt} 2 $RG80 96 $MIR;;
  m1)   pk PW5CT4MF_s96_r1$TAG ${I_M1:-$D/PW5CT4MF_s96.pt} 1 $RG80 96 $MIR;;
  p0)   pk PW5CT4F_s96_r0$TAG ${I_P0:-$D/PW5CT4F_s96.pt} 0 $RG80 96 --mirror "";;
  u1)   pk PW5CT6F_s300_r1$TAG ${I_U1:-$D/PW5CT6F_s300.pt} 1 $RG60 300 --mirror "";;
esac; done
pst "PRODK3_DONE $TAG [$JOBS]"
