#!/bin/bash
# 11-10: TD distillation students (train-only, STETT recipe + --tdkd m). Usage: job_tdkd.sh m seed [waitpid]
cd /workspace/cx; export CX_EVAL_BS=16
M=$1; S=$2
if [ -n "$3" ]; then while kill -0 $3 2>/dev/null; do sleep 20; done; fi
K="--hid 192 --layers 2 --cell mingru-H192 --epochs 14 --bs 16 --nb 15 --chunk 1000 --lr 1e-3 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --teacher /dev/shm/train_tchETT.npy --kd 30 --addvalid all --vrep 0 --evals 2 --unmix 1 --hier 128 --sside 48 --subset data/subset_all.npy --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --dist 1.0 --fast 1 --graph 1 --compile 1"
N=TDKD${M}_s$S
/venv/main/bin/python train.py --name $N $K --tdkd $M --seed $S > logs/$N.log 2>&1 && echo "${N}_DONE" >> logs/TDKD_queue.status || echo "${N}_FAIL" >> logs/TDKD_queue.status
