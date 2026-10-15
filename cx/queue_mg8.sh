#!/bin/bash
# teacher8 minGRU students: seed-variance twin and a 24-epoch run. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T8="--maskw data/train_pm.npy --teacher data/train_tch8.npy --kd 30 --dist 1.0 --lr 0.001 --bs 16 --chunk 1000 --cell mingru-H192 --layers 2 --hid 192"
waitfree 9000; python train.py --name MG8_d192L2_e14s2 --seed 92 --epochs 14 $T8 > logs/MG8_d192L2_e14s2.log 2>&1 & sleep 400
waitfree 9000; python train.py --name MG8_d192L2_e24 --seed 93 --epochs 24 $T8 > logs/MG8_d192L2_e24.log 2>&1 &
wait
