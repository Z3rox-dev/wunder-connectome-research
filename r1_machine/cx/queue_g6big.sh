#!/bin/bash
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt 11000 ] && [ $b -gt 11000 ] && break; sleep 60; done
python train.py --name G6_tcn384 --cell tcn --layers 11 --hid 384 --lr 0.0007 --bs 16 --seed 37 --epochs 10 --maskw data/train_pm.npy --teacher data/train_tch6.npy --kd 30 --dist 1.0 > logs/G6_tcn384.log 2>&1
