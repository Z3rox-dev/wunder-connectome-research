#!/bin/bash
# After the A9o timing check: cheaper LRU variants (teacher7 students) for more site-time margin. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
until grep -q "weighted_pearson\|Error\|Traceback" logs/check_A9o_full.log; do sleep 60; done
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T7="--maskw data/train_pm.npy --teacher data/train_tch7.npy --kd 30 --dist 1.0 --epochs 8 --bs 16 --chunk 1000 --lr 0.001"
waitfree 9000; python train.py --name LR7_d192L2N64 --cell lru-N64 --layers 2 --hid 192 --seed 73 $T7 > logs/LR7_d192L2N64.log 2>&1 & sleep 300
waitfree 9000; python train.py --name LR7_d160L2 --cell lru-N128 --layers 2 --hid 160 --seed 74 $T7 > logs/LR7_d160L2.log 2>&1 & sleep 300
waitfree 9000; python train.py --name LR7_d256L2 --cell lru-N128 --layers 2 --hid 256 --seed 75 $T7 > logs/LR7_d256L2.log 2>&1 &
wait
