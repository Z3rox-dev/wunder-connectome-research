#!/bin/bash
# B-version (train+valid) of A10 (LRU d192 L2, 14 epochs, teacher7). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt 12000 ] && [ $b -gt 12000 ] && break; sleep 60; done
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py --name LR7_d192L2_e14_full --addvalid all --cell lru-N128 --layers 2 --hid 192 --seed 76 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch7.npy --kd 30 --dist 1.0 --bs 16 --chunk 1000 --lr 0.001 > logs/LR7_d192L2_e14_full.log 2>&1
