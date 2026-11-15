#!/bin/bash
# LSTM-256 student of teacher7: fast numpy deployable (~42 us/row) as a timing-safe alternative to the LRU. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt 7000 ] && [ $b -gt 7000 ] && break; sleep 60; done
python train.py --name L7_lstm256 --cell lstm --layers 1 --hid 256 --seed 53 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch7.npy --kd 30 --dist 1.0 > logs/L7_lstm256.log 2>&1
