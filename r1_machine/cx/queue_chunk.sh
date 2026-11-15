#!/bin/bash
# Longer truncated-BPTT chunks for the deployable GRU (teacher5 student); compare with G5_gru128 (chunk 2000). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 20; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 40; done; }
M="--maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0 --layers 1 --hid 128 --seed 23 --epochs 8"
waitfree 6000; python train.py --name CK5k --chunk 5000 $M > logs/CK5k.log 2>&1 &
sleep 300; waitfree 7000; python train.py --name CK10k --chunk 10000 $M > logs/CK10k.log 2>&1 &
wait
