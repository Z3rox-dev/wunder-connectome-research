#!/bin/bash
# 11-10: CROSS-FIT counterpart: label members on train + V2 x3 (V1 never seen; LE8F-like recipe, graph path) with the new heads/weights. Usage: job_inp.sh NAME seed "extra flags"
cd /workspace/cx; export CX_EVAL_BS=16
N=$1_s$2
K="--addvalid v2 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --hier 128 --dist 1.0 --fast 1 --graph 1 --evals 4"
PY=/venv/main/bin/python; [ ! -x $PY ] && PY=/workspace/cx_lit_dae_nov09_env/bin/python
$PY train.py --name $N $K $3 --seed $2 > logs/$N.log 2>&1 && echo "${N}_DONE" >> logs/INW_queue.status || echo "${N}_FAIL" >> logs/INW_queue.status
