#!/bin/bash
# 11-10: train-only students (STETT recipe) of a mixture teacher. Usage: job_stmx.sh NAME seed TEACHER_TRAIN_FILE
cd /workspace/cx; export CX_EVAL_BS=16
N=$1_s$2
K="--hid 192 --layers 2 --cell mingru-H192 --epochs 14 --bs 16 --nb 15 --chunk 1000 --lr 1e-3 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --addvalid all --vrep 0 --evals 2 --unmix 1 --hier 128 --sside 48 --subset data/subset_all.npy --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --dist 1.0 --fast 1 --graph 1 --compile 1"
PY=/venv/main/bin/python; [ ! -x $PY ] && PY=/workspace/cx_lit_dae_nov09_env/bin/python
$PY train.py --name $N $K --teacher $3 --seed $2 > logs/$N.log 2>&1 && echo "${N}_DONE" >> logs/STMX_queue.status || echo "${N}_FAIL" >> logs/STMX_queue.status
