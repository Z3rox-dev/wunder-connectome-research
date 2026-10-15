#!/bin/bash
# Standardised levels + per-column quantile hinge embedding (--stdz 2). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 20; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 40; done; }
sleep 120; waitfree 5500; python train.py --name SZ2 --stdz 2 --maskw data/train_pm.npy --dist 1.0 --epochs 4 --layers 1 --hid 128 --seed 1 > logs/SZ2.log 2>&1 &
sleep 300; waitfree 5500; python train.py --name SZ3 --stdz 2 --maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0 --layers 1 --hid 128 --seed 23 --epochs 8 > logs/SZ3.log 2>&1 &
wait
