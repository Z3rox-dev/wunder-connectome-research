#!/bin/bash
# PRODUCTION B students (large tick, LX recipe) with the E8A teacher, train + ALL valid x3, seeds 96/197 in parallel. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchE8A.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2"
python train.py --name PB_s96 $B --seed 96 > logs/PB_s96.log 2>&1 &
sleep 90; python train.py --name PB_s197 $B --seed 197 > logs/PB_s197.log 2>&1 &
wait; echo PB_DONE >> logs/queue_lab.out
