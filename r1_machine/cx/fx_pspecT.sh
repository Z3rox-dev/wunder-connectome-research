#!/bin/bash
# production r3 specialists of the "train period" direction: NO valid sequences in the fine-tune (all train r3 sequences only), started from the nets BEFORE the F step; strong recipe (4 epochs, lr 4e-4), teacher CT6.
# usage: fx_pspecT.sh "JOBS"     JOBS out of: rg30 rg15 gla30 gla15   -> runs_x/PW5CT6_s96_r3t.pt (kd 30) / _r3h.pt (kd 15), PW5GCT4_s197_r3t.pt / _r3h.pt.   Jobs run one after the other in this process.
. /workspace/cx/fx_pspec_lib.sh
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
pt() { n=$1; init=$2; cell=$3; seed=$4; kd=$5
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $cell $WT --mirror "" --kd $kd --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset data/all_r3.npy --teacher $TSP --init $init --seed $seed --evals 1 > logs/$n.log 2>&1
  grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ] && pst "PSPEC_OK $n" || pst "PSPEC_FAIL $n"; }
pst "PSPECT_START [$1]"
for j in $1; do case $j in
  rg30)  pt PW5CT6_s96_r3t runs_x/PW5CT6_s96.pt rglru-H192-k4-c1536-g80 96 30;;
  rg15)  pt PW5CT6_s96_r3h runs_x/PW5CT6_s96.pt rglru-H192-k4-c1536-g80 96 15;;
  gla30) pt PW5GCT4_s197_r3t audit_wl5/PW5GCT4_s197.pt gla-H6-k8-d32-c1536-g60 197 30;;
  gla15) pt PW5GCT4_s197_r3h audit_wl5/PW5GCT4_s197.pt gla-H6-k8-d32-c1536-g60 197 15;;
esac; done
pst "PSPECT_DONE [$1]"
