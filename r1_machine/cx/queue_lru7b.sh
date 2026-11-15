#!/bin/bash
# Retry the deployable-size LRU (OOM'd under contention): wait for plenty of free memory. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt 12000 ] && [ $b -gt 12000 ] && break; sleep 60; done
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py --name LR7_d192L2 --cell lru-N128 --layers 2 --hid 192 --seed 71 --maskw data/train_pm.npy --teacher data/train_tch7.npy --kd 30 --dist 1.0 --epochs 8 --bs 16 --chunk 1000 --lr 0.001 > logs/LR7_d192L2.log 2>&1
