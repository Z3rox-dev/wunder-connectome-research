#!/bin/bash
# PRODUCTION "one more valid-only pass at the end" for the nets of the record RT174f (11-15): each regime specialist gets the F recipe restricted to the valid sequences of its regime
# (all valid sequences of the regime, labels with the true mask + valid teacher CT3F, 3 epochs, lr 2e-4, kd 30).  Lock-aware (max 3 trainings).  Names: <net>F2.
. /workspace/cx/fx_pspec_lib.sh
D=audit_wl5/agyF; MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"; RG80=rglru-H192-k4-c1536-g80; GLA=gla-H6-k8-d32-c1536-g60
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr|_vr2)?.py|train.py) --name" | wc -l; }
LOCK=/tmp/fx_slot.lock
waitslot() { while true; do exec 9>$LOCK; flock 9; if [ "$(ntr)" -lt 3 ]; then return; fi; flock -u 9; sleep 10; done; }
fl() { n=$1; init=$2; r=$3; cell=$4; seed=$5; shift 5
  [ -s $init ] || { pst "PSPEC_FAIL $n (missing $init)"; return; }
  waitslot
  ( CX_VREG=$r $PY -u agy_exp/train_wlob5_vr2.py --name $n --outdir /workspace/cx/runs_x --cell $cell $WT "$@" --kd 30 --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher /dev/shm/tch/train_tchCT3F.npy --init $init --seed $seed --evals 1 > logs/$n.log 2>&1 ) 9>&- &
  sleep 20; flock -u 9; wait
  grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ] && pst "PSPEC_OK $n" || pst "PSPEC_FAIL $n"; }
pst "FLAST_START"
fl PW5CT6F_s96_r3bF2 runs_x/PW5CT6F_s96_r3b.pt 3 $RG80 96 --mirror ""
fl PW5GCT4F_s197_r3bF2 runs_x/PW5GCT4F_s197_r3b.pt 3 $GLA 197 --mirror ""
fl PW5CT4F_s96_r0F2 runs_x/PW5CT4F_s96_r0.pt 0 $RG80 96 --mirror ""
fl PW5CT4MF_s96_r1F2 runs_x/PW5CT4MF_s96_r1.pt 1 $RG80 96 $MIR
fl PW5CT4MF_s96_r2F2 runs_x/PW5CT4MF_s96_r2.pt 2 $RG80 96 $MIR
pst "FLAST_DONE"
