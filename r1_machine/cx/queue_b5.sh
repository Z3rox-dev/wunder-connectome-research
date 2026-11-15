#!/bin/bash
# B-type (train+valid) version of the best deployable recipe (GRU 256, teacher5). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
until ! pgrep -f "queue_sz.sh" > /dev/null; do sleep 120; done
while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt 7000 ] && [ $b -gt 7000 ] && break; sleep 60; done
python train.py --name G5_gru256_full --addvalid all --layers 1 --hid 256 --seed 27 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0 > logs/G5_gru256_full.log 2>&1
