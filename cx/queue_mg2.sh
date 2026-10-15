#!/bin/bash
# minGRU d192L2 longer training (14 ep) + its train+valid twin. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
T7="--maskw data/train_pm.npy --teacher data/train_tch7.npy --kd 30 --dist 1.0 --epochs 14 --lr 0.001"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
waitfree 9000; python train.py --name MG7_d192L2_e14 --cell mingru-H192 --layers 2 --hid 192 --seed 83 --bs 16 --chunk 1000 $T7 > logs/MG7_d192L2_e14.log 2>&1 & sleep 400
wait
