#!/bin/bash
# queue (never more than 3 trainings): HA student -> HB student -> MA25CT4 (+F) -> F steps of agy's CT4 WL5 students.
#   HA = 0.5 TQU + 0.5 WLOB4ST (in sample on fit)  = honest analog of CT2 (old teacher + WL4 labels-only member)
#   HB = 0.25 TQU + 0.25 WLOB4ST + 0.5 WLOB5ST (2 views) = honest analog of CT3 / CT4 (adds the WL5 labels-only member)
# students: recipe of STW5N_s96 (fit only, seed 96), judged on BOTH clean judges (no member ever saw hold or V2).
cd /workspace/cx; PY=/venv/main/bin/python
LOG=logs/fx_queue3.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5.py|train.py) --name" | wc -l; }
waitslot() { sleep 5; while [ "$(ntr)" -ge 3 ]; do sleep 20; done; }
B="--cell rglru-H192-k4-c1536-g80 --layers 3 --hid 192 --epochs 8.0 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0 --mirror \"\" --odrop 0.04 --ema 0.995 --wd 0.015 --seed 96 --evals 1 --outdir /workspace/cx/runs_x --kd 30 --addvalid \"\" --vrep 0"
stu() { n=$1; t=$2
  ( export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
    eval "$PY -u agy_exp/train_wlob5.py --name $n $B --teacher $t" > logs/$n.log 2>&1
    if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "Q3_OK $n"; else st "Q3_FAIL $n"; fi ) & }
st Q3_START
until grep -q "MACT4_OK MA15CT4F_s96\|MACT4_FAIL" logs/fx_mact4.log; do sleep 15; done      # the r0 student and its short F step first: never a fourth process
waitslot; stu STW5HAN_s96 /workspace/tch_oof/train_tchHA.npy; st "Q3_LAUNCHED HA"; sleep 90
waitslot; stu STW5HBN_s96 /workspace/tch_oof/train_tchHB.npy; st "Q3_LAUNCHED HB"; sleep 90
waitslot
( export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 WLOB_STALE2=0 CX_QTD=1 CX_FASTSCAN=1; unset CX_NOPIN
  T=/workspace/tch_oof/ct4/train_tchCT4.npy; TF=/dev/shm/tch/train_tchCT3F.npy
  C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
  $PY train.py --name MA25CT4_s197 $C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2 --teacher $T --tick 1 --nb 25 --seed 197 > logs/MA25CT4_s197.log 2>&1
  if grep -q "^DONE" logs/MA25CT4_s197.log && [ -s runs/MA25CT4_s197_last.pt ]; then st "Q3_OK MA25CT4_s197"
    $PY train.py --name MA25CT4F_s197 $C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7 --teacher $TF --tick 1 --nb 25 --init runs/MA25CT4_s197_last.pt > logs/MA25CT4F_s197.log 2>&1
    grep -q "^DONE" logs/MA25CT4F_s197.log && [ -s runs/MA25CT4F_s197.pt ] && st "Q3_OK MA25CT4F_s197" || st "Q3_FAIL MA25CT4F_s197"
  else st "Q3_FAIL MA25CT4_s197"; fi ) &
st "Q3_LAUNCHED MA25CT4"; sleep 90
waitslot; ./fx_fct4.sh; st "Q3_FCT4_END"
wait
st Q3_DONE
