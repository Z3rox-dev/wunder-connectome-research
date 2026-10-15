#!/bin/bash
# Same deployable LRU budget, more training / different shape. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T7="--maskw data/train_pm.npy --teacher data/train_tch7.npy --kd 30 --dist 1.0 --bs 16 --chunk 1000 --lr 0.001"
waitfree 9000; python train.py --name LR7_d192L2_e14 --cell lru-N128 --layers 2 --hid 192 --seed 76 --epochs 14 $T7 > logs/LR7_d192L2_e14.log 2>&1 & sleep 300
waitfree 9000; python train.py --name LR7_d160L3 --cell lru-N128 --layers 3 --hid 160 --seed 77 --epochs 8 $T7 > logs/LR7_d160L3.log 2>&1 &
wait
