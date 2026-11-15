#!/bin/bash
# EMA of weights on the deployable GRU-256 recipe (teacher5). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
until ! pgrep -f "queue_sz.sh" > /dev/null; do sleep 120; done; sleep 200
while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt 7000 ] && [ $b -gt 7000 ] && break; sleep 60; done
python train.py --name E5_gru256 --ema 0.9995 --layers 1 --hid 256 --seed 27 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0 > logs/E5_gru256.log 2>&1
