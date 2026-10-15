#!/bin/bash
# Wider single GRU for the site budget (~33 min est.). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
while true; do a=$(gfree); sleep 20; b=$(gfree); [ $a -gt 6500 ] && [ $b -gt 6500 ] && break; sleep 40; done
python train.py --name G5_gru320 --layers 1 --hid 320 --seed 29 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0 > logs/G5_gru320.log 2>&1
