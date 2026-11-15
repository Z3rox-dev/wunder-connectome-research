#!/bin/bash
# Two-layer GRU 2x192 student (site budget ~40 min est.), after the 320 run has started. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
until [ -s logs/G5_gru320.log ]; do sleep 60; done; sleep 300
while true; do a=$(gfree); sleep 20; b=$(gfree); [ $a -gt 6500 ] && [ $b -gt 6500 ] && break; sleep 40; done
python train.py --name G5_gru2x192 --layers 2 --hid 192 --seed 30 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0 > logs/G5_gru2x192.log 2>&1
