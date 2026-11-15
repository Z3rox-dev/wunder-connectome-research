#!/bin/bash
# PRODUCTION r0 fine-tune of the minGRU pair with a chosen teacher weight (twins: kd 120 = +19.6 on the pair, next-period judge).  The pair is used on r0 only.
# usage: fx_prodmg.sh KD TAG     -> runs/MA15CT4F_s96_r0<TAG>.pt, runs/MA25CT4F_s197_r0<TAG>.pt   (4 epochs, lr 2e-4, all r0 train sequences, teacher CT4, from the post-F production nets)
cd /workspace/cx; PY=/venv/main/bin/python; KD=$1; TAG=$2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 WLOB_STALE2=0 CX_QTD=1 CX_FASTSCAN=1; unset CX_NOPIN
PLOG=logs/fx_pspec.log; pst() { echo "$1 $(date -u +%FT%TZ)" >> $PLOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr|_vr2)?.py|train.py) --name" | wc -l; }
waitslot() { sleep 4; while [ "$(ntr)" -ge 3 ]; do sleep 8; done; }
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
T4=/workspace/tch_oof/ct4/train_tchCT4.npy
ft() { n=$1; base=$2; tick=$3; nb=$4
  [ -s $base ] || { pst "PSPEC_FAIL $n (missing $base)"; return; }
  waitslot
  $PY train.py --name $n $C --kd $KD --epochs 4 --lr 0.0002 --subset data/all_r0.npy --evals 1 --seed 7 --teacher $T4 --tick $tick --nb $nb --init $base > logs/$n.log 2>&1
  grep -q "^DONE" logs/$n.log && [ -s runs/$n.pt ] && pst "PSPEC_OK $n" || pst "PSPEC_FAIL $n"; }
pst "PRODMG_START kd $KD tag $TAG"
ft MA15CT4F_s96_r0$TAG runs/MA15CT4F_s96_last.pt 3 15
ft MA25CT4F_s197_r0$TAG runs/MA25CT4F_s197_last.pt 1 25
pst "PRODMG_DONE $TAG"
