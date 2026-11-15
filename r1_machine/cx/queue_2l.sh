#!/bin/bash
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
until [ -s logs/G6_gru256.log ]; do sleep 60; done; sleep 600
while true; do a=$(gfree); sleep 20; b=$(gfree); [ $a -gt 7500 ] && [ $b -gt 7500 ] && break; sleep 40; done
python train.py --name G5_gru2x192 --layers 2 --hid 192 --seed 30 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0 > logs/G5_gru2x192.log 2>&1
