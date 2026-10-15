#!/bin/bash
# "clean the spikes" tests, started only when the GPU has room; never stops the machine
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 20; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 40; done; }
M="--maskw data/train_pm.npy --dist 1.0 --epochs 4 --layers 1 --hid 128 --seed 1"
waitfree 6000; python train.py --name CL1_clip13 --yclip 1.3 $M > logs/CL1_clip13.log 2>&1 &
sleep 240; waitfree 6000; python train.py --name CL2_clip09 --yclip 0.9 $M > logs/CL2_clip09.log 2>&1 &
sleep 240; waitfree 6000; python train.py --name CL3_wpow05 --wpow 0.5 $M > logs/CL3_wpow05.log 2>&1 &
wait
