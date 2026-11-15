#!/bin/bash
# Standardised level inputs (--stdz): no-KD 4-epoch test vs V1_dist, and teacher5 GRU-128 student vs G5_gru128. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 20; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 40; done; }
waitfree 5500; python train.py --name SZ0 --stdz 1 --maskw data/train_pm.npy --dist 1.0 --epochs 4 --layers 1 --hid 128 --seed 1 > logs/SZ0.log 2>&1 &
sleep 300; waitfree 5500; python train.py --name SZ1 --stdz 1 --maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0 --layers 1 --hid 128 --seed 23 --epochs 8 > logs/SZ1.log 2>&1 &
wait
