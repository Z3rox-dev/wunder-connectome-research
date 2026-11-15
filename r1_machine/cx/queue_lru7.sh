#!/bin/bash
# LRU students of teacher7: deployable size (d192 L2) and full size (d256 L3). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
T7="--maskw data/train_pm.npy --teacher data/train_tch7.npy --kd 30 --dist 1.0 --epochs 8 --bs 16 --chunk 1000 --lr 0.001"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
waitfree 8000; python train.py --name LR7_d192L2 --cell lru-N128 --layers 2 --hid 192 --seed 71 $T7 > logs/LR7_d192L2.log 2>&1 & sleep 600
waitfree 9000; python train.py --name LR7_d256L3 --cell lru-N128 --layers 3 --hid 256 --seed 72 $T7 > logs/LR7_d256L3.log 2>&1 &
wait
