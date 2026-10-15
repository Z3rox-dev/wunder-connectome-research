#!/bin/bash
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
sleep 400
while true; do a=$(gfree); sleep 20; b=$(gfree); [ $a -gt 7000 ] && [ $b -gt 7000 ] && break; sleep 40; done
python train.py --name G5_gru192 --layers 1 --hid 192 --seed 24 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0 > logs/G5_gru192.log 2>&1
