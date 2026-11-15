#!/bin/bash
# fit-only minGRU r0 students of the production CT2 teacher (recipes of MA15CT2 / MA25CT2 without valid and without the hold pieces): same class as STW5CT2N_s96,
# for a like-for-like study of the r0 gate (share, threshold, partner) on the two judges.
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 WLOB_STALE2=0 CX_QTD=1 CX_FASTSCAN=1; unset CX_NOPIN
LOG=logs/fx_ma2n.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5.py|train.py) --name" | wc -l; }
waitslot() { sleep 5; while [ "$(ntr)" -ge 3 ]; do sleep 20; done; }
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
one() { n=$1; tick=$2; nb=$3; seed=$4
  $PY train.py --name ${n}_s$seed $C --epochs 14 --lr 0.001 --evals 2 --teacher /dev/shm/tch/train_tchCT2.npy --tick $tick --nb $nb --seed $seed > logs/${n}_s$seed.log 2>&1
  grep -q "^DONE" logs/${n}_s$seed.log && st "MA2N_OK ${n}_s$seed" || st "MA2N_FAIL ${n}_s$seed"; }
st MA2N_START
waitslot; ( one MA15CT2N 3 15 96 ) &
sleep 120
waitslot; ( one MA25CT2N 1 25 197 ) &
wait
st MA2N_DONE
