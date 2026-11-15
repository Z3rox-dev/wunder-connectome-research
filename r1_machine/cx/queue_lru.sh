#!/bin/bash
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
T5="--maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0 --epochs 8"
waitfree 9000; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py --name LR5_lru256 --cell lru-N128 --layers 3 --hid 256 --lr 0.001 --bs 16 --chunk 1000 --seed 61 $T5 > logs/LR5_lru256.log 2>&1
