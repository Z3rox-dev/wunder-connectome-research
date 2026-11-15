#!/bin/bash
# 11-10 PRODUCTION v1, SECOND SEED SET (s300) of the four students from the same mixture teachers (MXA/MXB) + F-step variant X (cross-fitted mixture F teachers). Runs on s2.
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1
PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/prod_v1_seed2.status
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
M="$C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2"
F="$C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7"
one() {   # one NAME TEACHERSUF "head flags" : main stage then F-step X
  $PY train.py --name $1_s300 $M --teacher /dev/shm/train_tch$2.npy $3 --seed 300 > logs/$1_s300.log 2>&1
  [ -f runs/$1_s300_last.pt ] || { echo "$1_s300_FAIL" >> $ST; return; }
  $PY train.py --name $1X_s300 $F --teacher /dev/shm/train_tch$2X.npy $3 --init runs/$1_s300_last.pt > logs/$1X_s300.log 2>&1
  [ -f runs/$1X_s300.pt ] && echo "$1X_s300_DONE" >> $ST || echo "$1X_s300_FAIL" >> $ST
}
one MB15 MXB "--sx 256,2048 --tick 3 --nb 15" &
sleep 60
one MB25 MXB "--sx 256,2048 --tick 1 --nb 25" &
sleep 60
one MA15 MXA "--tick 3 --nb 15" &
P3=$!
wait -n      # when the first of the three is done, start the fourth
one MA25 MXA "--tick 1 --nb 25" &
wait
echo SEED2_DONE >> $ST
