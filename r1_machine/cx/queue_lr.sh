#!/bin/bash
# start the long low-LR run as soon as the GPU has room (>9 GB free); never stops the machine
cd /workspace/cx; source /venv/main/bin/activate
until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -gt 9000 ]; do sleep 60; done
python train.py --name LR1_tcn30 --cell tcn --layers 9 --hid 128 --lr 0.0003 --seed 31 --epochs 30 --maskw data/train_pm.npy --teacher data/train_tch3.npy --kd 30 --dist 1.0 > logs/LR1_tcn30.log 2>&1
