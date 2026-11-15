#!/bin/bash
# r1 (session Fable), 11-13 05:50 UTC: FAST TRACK members for the third-generation teacher CT3 = CT2 + WorldLOB5 (RG-LRUv5) label members.  Replaces w5m.sh (same recipe).
# Order chosen so that the students can start ~3 hours earlier: the 8-epoch student phase needs only the PRODUCTION members (WL5P: train + all valid x3),
# the short F step needs the CROSS-FIT members (WL5V1 / WL5V2), which can arrive while the students train.
#   slot A: WL5P_s96  (g40)        slot C: WL5P_s197 (g60)        slot B: WL5V2_s197 (already running, pid $1) -> WL5V2_s96
# (WL5V1_s96 and WL5V1_s197 are done.)  Never more than 3 trainings on the GPU.
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
PY=/venv/main/bin/python; OUTP=/workspace/cx/runs_p; ST=/workspace/cx/logs/fb_status.txt; VPID=$1
run() { n=$1; shift; for try in 1 2 3; do grep -q "^DONE" logs/$n.log 2>/dev/null && [ -s $OUTP/$n.pt ] && return 0; "$@" > logs/$n.log 2>&1; grep -q "^DONE" logs/$n.log && [ -s $OUTP/$n.pt ] && return 0; echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST; sleep 5; done; return 1; }
mem() { v=$1; s=$2; g=$3; a=$4
  run WL5${v}_s$s $PY -u agy_exp/train_wlob5.py --name WL5${v}_s$s --cell rglru-H192-k4-c1536-$g --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --epochs 7.0 --kd 0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --evals 1 --save_all_evals 0 --subset data/subset_all.npy --vrep 3 --outdir $OUTP --addvalid $a --seed $s; }
echo "CT3M_START $(date -u +%FT%TZ)" >> $ST
( mem P 96 g40 all; echo "CT3M_PA_END $(date -u +%FT%TZ)" >> $ST ) &
( sleep 40; mem P 197 g60 all; echo "CT3M_PC_END $(date -u +%FT%TZ)" >> $ST ) &
( while kill -0 $VPID 2>/dev/null; do sleep 15; done
  mem V2 197 g60 v2; echo "CT3M_V197_END $(date -u +%FT%TZ)" >> $ST
  mem V2 96 g40 v2; echo "CT3M_V_END $(date -u +%FT%TZ)" >> $ST ) &
wait
ok=1; for n in WL5P_s96 WL5P_s197 WL5V1_s96 WL5V1_s197 WL5V2_s96 WL5V2_s197; do grep -q "^DONE" logs/$n.log 2>/dev/null && [ -s $OUTP/$n.pt ] || ok=0; done
[ $ok = 1 ] && echo "CT3M_DONE $(date -u +%FT%TZ)" >> $ST || echo "CT3M_FAIL $(date -u +%FT%TZ)" >> $ST
