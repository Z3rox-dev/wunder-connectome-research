#!/bin/bash
# production r3 specialists of the "train period" direction: NO valid sequences in the fine-tune (all train r3 sequences only), teacher weight KD (arg 1, default 15); strong recipe (4 epochs, lr 4e-4), post-F starting nets.
# usage: fx_pspecH.sh [KD] [TAG]   -> runs_x/PW5CT6F_s96_r3<TAG>.pt, PW5GCT4F_s197_r3<TAG>.pt   (TAG default h)
. /workspace/cx/fx_pspec_lib.sh
KD=${1:-15}; TAG=${2:-h}; D=audit_wl5/agyF
WH="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
ph() { n=$1; init=$2; cell=$3; seed=$4
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $cell $WH --mirror "" --kd $KD --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset data/all_r3.npy --teacher $TSP --init $init --seed $seed --evals 1 > logs/$n.log 2>&1
  grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ] && pst "PSPEC_OK $n" || pst "PSPEC_FAIL $n"; }
pst "PSPECH_START kd $KD tag $TAG"
ph PW5CT6F_s96_r3$TAG runs_x/PW5CT6F_s96.pt rglru-H192-k4-c1536-g80 96
ph PW5GCT4F_s197_r3$TAG $D/PW5GCT4F_s197.pt gla-H6-k8-d32-c1536-g60 197
pst "PSPECH_DONE $TAG"
