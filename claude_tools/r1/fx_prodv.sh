#!/bin/bash
# PRODUCTION: continue an already specialised net with pure distillation on the train sequences of the regime PLUS its valid sequences (x1, valid teacher CT3F as in the record's specialists).
# Hedge for the case that long train-only distillation erases useful knowledge of the valid period (cannot be measured with fit-only twins).  Lock-aware (max 3 trainings).
# usage: fx_prodv.sh KD EPOCHS LR NAME INIT REG CELLTAG SEED [extra trainer args]      CELLTAG: rg80 | rg60 | gla
. /workspace/cx/fx_pspec_lib.sh
KD=$1; EP=$2; LR=$3; n=$4; init=$5; r=$6; case $7 in rg80) cell=rglru-H192-k4-c1536-g80;; rg60) cell=rglru-H192-k4-c1536-g60;; gla) cell=gla-H6-k8-d32-c1536-g60;; esac; seed=$8; shift 8
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr|_vr2)?.py|train.py) --name" | wc -l; }
LOCK=/tmp/fx_slot.lock
waitslot() { while true; do exec 9>$LOCK; flock 9; if [ "$(ntr)" -lt 3 ]; then return; fi; flock -u 9; sleep 10; done; }
[ -s $init ] || { pst "PSPEC_FAIL $n (missing $init)"; exit 1; }
pst "PRODV_START $n kd $KD ep $EP lr $LR init $init"
waitslot
( CX_VREG=$r $PY -u agy_exp/train_wlob5_vr.py --name $n --outdir /workspace/cx/runs_x --cell $cell $WT "$@" --kd $KD --odrop 0.03 --ema 0.98 --epochs $EP --lr $LR --wd 0.01 --addvalid all --vrep 1 --subset data/all_r$r.npy --teacher $TSP --init $init --seed $seed --evals 1 > logs/$n.log 2>&1 ) 9>&- &
sleep 20; flock -u 9; wait
grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ] && pst "PSPEC_OK $n" || pst "PSPEC_FAIL $n"
