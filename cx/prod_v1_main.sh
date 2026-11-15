#!/bin/bash
# 11-10 PRODUCTION v1, part run on main: A student TK25 s197 (+ F-step) from the mixture teacher MXA copied from s2 (data/train_tchMXA.npy, valid_tchMXA.npy, valid_tchMXAF.npy)
cd /workspace/cx; export CX_EVAL_BS=16 CX_FASTSCAN=1
ST=logs/prod_v1_main.status; fail() { echo "$1_FAIL" >> $ST; exit 1; }
ln -sf /workspace/cx/data/train_tchMXA.npy data/train_tchMXAF.npy
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
M="$C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2"
F="$C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7"
/venv/main/bin/python train.py --name MA25_s197 $M --teacher data/train_tchMXA.npy --tick 1 --nb 25 --seed 197 > logs/MA25_s197.log 2>&1
[ -f runs/MA25_s197_last.pt ] || fail MA25_s197
/venv/main/bin/python train.py --name MA25F_s197 $F --teacher data/train_tchMXAF.npy --tick 1 --nb 25 --init runs/MA25_s197_last.pt > logs/MA25F_s197.log 2>&1
[ -f runs/MA25F_s197.pt ] || fail MA25F_s197
echo MAIN_A25_DONE >> $ST
