#!/bin/bash
# B-version (train+valid) of the deployable LRU (A9 recipe). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
sleep 600; while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt 12000 ] && [ $b -gt 12000 ] && break; sleep 60; done
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py --name LR7_d192L2_full --addvalid all --cell lru-N128 --layers 2 --hid 192 --seed 71 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch7.npy --kd 30 --dist 1.0 --bs 16 --chunk 1000 --lr 0.001 > logs/LR7_d192L2_full.log 2>&1
