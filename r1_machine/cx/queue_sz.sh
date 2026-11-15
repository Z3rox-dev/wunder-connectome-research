#!/bin/bash
# Single sequential queue (no competing launchers) for the input-preprocessing tests. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
NK="--maskw data/train_pm.npy --dist 1.0 --epochs 4 --layers 1 --hid 128 --seed 1"
KD="--maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0 --layers 1 --hid 128 --seed 23 --epochs 8"
waitfree 7000; python train.py --name SZ0 --stdz 1 $NK > logs/SZ0.log 2>&1 & sleep 240
waitfree 7000; python train.py --name SZ2 --stdz 2 $NK > logs/SZ2.log 2>&1 & sleep 240
waitfree 7000; python train.py --name SZ1 --stdz 1 $KD > logs/SZ1.log 2>&1 & sleep 240
waitfree 7000; python train.py --name SZ3 --stdz 2 $KD > logs/SZ3.log 2>&1 &
wait
