#!/bin/bash
# LSTM variants (teacher5): 2x192 and 1x320. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
T5="--maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0 --epochs 8"
waitfree 7000; python train.py --name L5_lstm2x192 --cell lstm --layers 2 --hid 192 --seed 51 $T5 > logs/L5_lstm2x192.log 2>&1 & sleep 400
waitfree 7000; python train.py --name L5_lstm320 --cell lstm --layers 1 --hid 320 --seed 52 $T5 > logs/L5_lstm320.log 2>&1 &
wait
