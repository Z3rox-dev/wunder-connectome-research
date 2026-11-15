#!/bin/bash
# 11-10: exact decoded i0 quote path as member inputs (CX_XPATH=1), LE8T recipe, train-only. Pool of 3 concurrent jobs. Usage: job_xpath.sh NAME seed...
cd /workspace/cx; export CX_EVAL_BS=16
NAME=$1; shift
K="--addvalid v1 --vrep 0 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --kd 0 --unmix 1 --sside 48 --hier 128 --lr 1e-3 --dist 1.0 --fast 1 --graph 1 --maskw data/train_pm.npy --evals 4"
run() { s=$1; CX_XPATH=1 /venv/main/bin/python train.py --name ${NAME}_s$s $K --seed $s > logs/${NAME}_s$s.log 2>&1 && echo "${NAME}_s${s}_DONE" >> logs/${NAME}_queue.status || echo "${NAME}_s${s}_FAIL" >> logs/${NAME}_queue.status; }
export -f run; export NAME K
printf "%s\n" "$@" | xargs -P 3 -I{} bash -c 'run {}'
echo "${NAME}_QUEUE_END" >> logs/${NAME}_queue.status
