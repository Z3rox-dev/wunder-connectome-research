#!/bin/bash
# Architecture check asked by the user: LSTM instead of GRU (same recipe as G5_gru256). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt 7000 ] && [ $b -gt 7000 ] && break; sleep 60; done
python train.py --name L5_lstm256 --cell lstm --layers 1 --hid 256 --seed 27 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0 > logs/L5_lstm256.log 2>&1
