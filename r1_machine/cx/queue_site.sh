#!/bin/bash
# Site-oriented students within the 60-min CPU budget: wider GRU and a second GRU-192 seed (for a 2-model ensemble). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 20; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 40; done; }
M="--maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0 --layers 1 --epochs 8"
waitfree 6500; python train.py --name G5_gru256 --hid 256 --seed 27 $M > logs/G5_gru256.log 2>&1 &
sleep 300; waitfree 6000; python train.py --name G5_gru192b --hid 192 --seed 28 $M > logs/G5_gru192b.log 2>&1 &
wait
