#!/bin/bash
# PRODUCTION regime specialists, train-only, with a chosen teacher weight (the "next period" direction: more teacher).  Same recipes as the nets of RT183f / RT200f, only kd changes.
# usage: fx_prodk.sh KD TAG "JOBS"   JOBS out of: rg3 gla3 m2 m1 p0 u1     (one after the other in this process; start several processes for several lanes)
#   rg3  PW5CT6_s96_r3<TAG>     strong (4 ep, lr 4e-4) from the pre-F RG net          gla3 PW5GCT4_s197_r3<TAG>  strong, from the pre-F GLA net
#   m2   PW5CT4MF_s96_r2<TAG>   mild (2 ep, lr 2e-4), mirrored net                    m1   PW5CT4MF_s96_r1<TAG>  mild (3 ep)
#   p0   PW5CT4F_s96_r0<TAG>    mild (3 ep), r0 gate partner                          u1   PW5CT6F_s300_r1<TAG>  mild (3 ep), second r1 net (generalist so far)
. /workspace/cx/fx_pspec_lib.sh
KD=$1; TAG=$2; JOBS=$3; D=audit_wl5/agyF; MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"; RG80=rglru-H192-k4-c1536-g80; RG60=rglru-H192-k4-c1536-g60; GLA=gla-H6-k8-d32-c1536-g60
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr|_vr2)?.py|train.py) --name" | wc -l; }
waitslot() { sleep 4; while [ "$(ntr)" -ge 3 ]; do sleep 10; done; }
okp() { grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ] && pst "PSPEC_OK $1" || pst "PSPEC_FAIL $1"; }
pk() { n=$1; init=$2; r=$3; cell=$4; seed=$5; ep=$6; lr=$7; shift 7
  [ -s $init ] || { pst "PSPEC_FAIL $n (missing $init)"; return; }
  waitslot
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $cell $WT "$@" --kd $KD --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid "" --vrep 0 --subset data/all_r$r.npy --teacher $TSP --init $init --seed $seed --evals 1 > logs/$n.log 2>&1; okp $n; }
pst "PRODK_START kd $KD tag $TAG jobs [$JOBS]"
for j in $JOBS; do case $j in
  rg3)  pk PW5CT6_s96_r3$TAG runs_x/PW5CT6_s96.pt 3 $RG80 96 4.0 0.0004 --mirror "";;
  gla3) pk PW5GCT4_s197_r3$TAG audit_wl5/PW5GCT4_s197.pt 3 $GLA 197 4.0 0.0004 --mirror "";;
  m2)   pk PW5CT4MF_s96_r2$TAG $D/PW5CT4MF_s96.pt 2 $RG80 96 2.0 0.0002 $MIR;;
  m1)   pk PW5CT4MF_s96_r1$TAG $D/PW5CT4MF_s96.pt 1 $RG80 96 3.0 0.0002 $MIR;;
  p0)   pk PW5CT4F_s96_r0$TAG $D/PW5CT4F_s96.pt 0 $RG80 96 3.0 0.0002 --mirror "";;
  u1)   pk PW5CT6F_s300_r1$TAG $D/PW5CT6F_s300.pt 1 $RG60 300 3.0 0.0002 --mirror "";;
esac; done
pst "PRODK_DONE $TAG [$JOBS]"
