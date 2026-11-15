#!/bin/bash
# 11-10: IN-PERIOD students (STE8 recipe: train + V1 x3, kd 30) of the in-period mixture teacher MXE; V2 never seen. Usage: job_stme.sh seed
cd /workspace/cx; export CX_EVAL_BS=16
until grep -q "^DONE" logs/mix_MXE.log; do sleep 30; done
N=STME_s$1
K="--hid 192 --layers 2 --cell mingru-H192 --epochs 14 --bs 16 --nb 15 --chunk 1000 --lr 1e-3 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --addvalid v1 --vrep 3 --evals 2 --unmix 1 --hier 128 --sside 48 --kdreg 0.5,0.5,0.5,2 --dist 1.0 --fast 1 --graph 1 --compile 1"
/venv/main/bin/python train.py --name $N $K --teacher data/train_tchMXE.npy --seed $1 > logs/$N.log 2>&1 && echo "${N}_DONE" >> logs/STME_queue.status || echo "${N}_FAIL" >> logs/STME_queue.status
