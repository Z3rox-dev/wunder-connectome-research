#!/bin/bash
# relaunch the teacher5 transformer student once the GPU has room; never stops the machine
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
while true; do a=$(gfree); sleep 20; b=$(gfree); [ $a -gt 10000 ] && [ $b -gt 10000 ] && break; sleep 40; done
python train.py --name G5_tf --cell tf-k512-s512-h8 --layers 6 --hid 256 --lr 0.0005 --seed 22 --epochs 12 --maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0 > logs/G5_tf.log 2>&1
