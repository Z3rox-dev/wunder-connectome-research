#!/bin/bash
# B-version (train+valid) of the minGRU d192L2 e14. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
waitfree 9000; python train.py --name MG7_d192L2_e14_full --addvalid all --cell mingru-H192 --layers 2 --hid 192 --seed 84 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch7.npy --kd 30 --dist 1.0 --bs 16 --chunk 1000 --lr 0.001 > logs/MG7_d192L2_e14_full.log 2>&1
