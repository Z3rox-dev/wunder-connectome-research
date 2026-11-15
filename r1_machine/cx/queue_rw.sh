#!/bin/bash
# Large-tick up-weighting (site-oriented), compared with G5_gru128 via eval_mix (train-mix valid). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
M="--maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0 --layers 1 --hid 128 --seed 23 --epochs 8"
waitfree 5500; python train.py --name RW15 --rw3 1.5 $M > logs/RW15.log 2>&1 & sleep 300
waitfree 5500; python train.py --name RW25 --rw3 2.5 $M > logs/RW25.log 2>&1 &
wait
python eval_mix.py G5_gru128 RW15 RW25 > logs/rw_eval.log 2>&1
