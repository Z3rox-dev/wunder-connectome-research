#!/bin/bash
# PRODUCTION r0 fine-tune of the minGRU pair with chosen teacher weight and strength (lock-aware: never more than 3 trainings).
# usage: fx_prodmg2.sh KD TAG EPOCHS LR   -> runs/MA15CT4F_s96_r0<TAG>.pt, runs/MA25CT4F_s197_r0<TAG>.pt   (all r0 train sequences, teacher CT4, from the post-F production nets)
cd /workspace/cx; PY=/venv/main/bin/python; KD=$1; TAG=$2; EP=$3; LR=$4
PLOG=logs/fx_pspec.log; pst() { echo "$1 $(date -u +%FT%TZ)" >> $PLOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr|_vr2)?.py|train.py) --name" | wc -l; }
LOCK=/tmp/fx_slot.lock
waitslot() { while true; do exec 9>$LOCK; flock 9; if [ "$(ntr)" -lt 3 ]; then return; fi; flock -u 9; sleep 10; done; }
T4=/workspace/tch_oof/ct4/train_tchCT4.npy
ft() { n=$1; base=$2; tick=$3; nb=$4
  [ -s $base ] || { pst "PSPEC_FAIL $n (missing $base)"; return; }
  waitslot
  ( export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 WLOB_STALE2=0 CX_QTD=1 CX_FASTSCAN=1; unset CX_NOPIN
    $PY train.py --name $n --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1 --kd $KD --epochs $EP --lr $LR --subset data/all_r0.npy --evals 1 --seed 7 --teacher $T4 --tick $tick --nb $nb --init $base > logs/$n.log 2>&1 ) 9>&- &
  sleep 20; flock -u 9; wait
  grep -q "^DONE" logs/$n.log && [ -s runs/$n.pt ] && pst "PSPEC_OK $n" || pst "PSPEC_FAIL $n"; }
pst "PRODMG3_START kd $KD tag $TAG ep $EP lr $LR"
ft MA15CT4F_s96_r0$TAG ${I_MG15:-runs/MA15CT4F_s96_last.pt} 3 15
ft MA25CT4F_s197_r0$TAG ${I_MG25:-runs/MA25CT4F_s197_last.pt} 1 25
pst "PRODMG3_DONE $TAG"
