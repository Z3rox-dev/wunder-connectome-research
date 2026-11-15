#!/bin/bash
# Sharpness-aware minimisation (stale-gradient SAM) on the deployable GRU recipe; compare with G5_gru128. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
M="--maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0 --layers 1 --hid 128 --seed 23 --epochs 8"
waitfree 6000; python train.py --name SAM05 --sam 0.05 $M > logs/SAM05.log 2>&1 & sleep 300
waitfree 6000; python train.py --name SAM02 --sam 0.02 $M > logs/SAM02.log 2>&1 &
wait
