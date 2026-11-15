#!/bin/bash
# production regime specialists with a chosen teacher weight (kd), same data as the current ones (train sequences of the regime + its valid sequences x1, train teacher CT6 / valid teacher CT3F).
# usage: fx_pspecK.sh KD TAG "JOBS"     JOBS = space separated list out of: rg3 gla3 m2 m1 p0      (r3 strong: 4 ep lr 4e-4; r2 mild 2 ep; r1 / r0 mild 3 ep; lr 2e-4)
# names: PW5CT6F_s96_r3<TAG>, PW5GCT4F_s197_r3<TAG>, PW5CT4MF_s96_r2<TAG>, PW5CT4MF_s96_r1<TAG>, PW5CT4F_s96_r0<TAG>.   Jobs run one after the other in this process (start several processes for several lanes).
. /workspace/cx/fx_pspec_lib.sh
KD=$1; TAG=$2; JOBS=$3; D=audit_wl5/agyF; MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"; RG80=rglru-H192-k4-c1536-g80; GLA=gla-H6-k8-d32-c1536-g60
WK="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
pk() { n=$1; init=$2; r=$3; cell=$4; seed=$5; ep=$6; lr=$7; shift 7
  CX_VREG=$r $PY -u agy_exp/train_wlob5_vr.py --name $n --outdir /workspace/cx/runs_x --cell $cell $WK "$@" --kd $KD --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid all --vrep 1 --subset data/all_r$r.npy --teacher $TSP --init $init --seed $seed --evals 1 > logs/$n.log 2>&1
  grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ] && pst "PSPEC_OK $n" || pst "PSPEC_FAIL $n"; }
pst "PSPECK_START kd $KD tag $TAG jobs [$JOBS]"
for j in $JOBS; do case $j in
  rg3)  pk PW5CT6F_s96_r3$TAG runs_x/PW5CT6F_s96.pt 3 $RG80 96 4.0 0.0004 --mirror "";;
  gla3) pk PW5GCT4F_s197_r3$TAG $D/PW5GCT4F_s197.pt 3 $GLA 197 4.0 0.0004 --mirror "";;
  m2)   pk PW5CT4MF_s96_r2$TAG $D/PW5CT4MF_s96.pt 2 $RG80 96 2.0 0.0002 $MIR;;
  m1)   pk PW5CT4MF_s96_r1$TAG $D/PW5CT4MF_s96.pt 1 $RG80 96 3.0 0.0002 $MIR;;
  p0)   pk PW5CT4F_s96_r0$TAG $D/PW5CT4F_s96.pt 0 $RG80 96 3.0 0.0002 --mirror "";;
esac; done
pst "PSPECK_DONE $TAG [$JOBS]"
