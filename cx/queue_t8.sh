#!/bin/bash
# teacher8 (G7_tcn256 + MG7_d256L3 + G6_tcn256 + MG7_d192L2, valid .6918) then a deployable minGRU student. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
waitfree 7000; python teacher.py 8 G7_tcn256 MG7_d256L3 G6_tcn256 MG7_d192L2 > logs/teacher8.log 2>&1
grep -q DONE logs/teacher8.log || { echo TEACHER8_FAILED; exit 1; }
T8="--maskw data/train_pm.npy --teacher data/train_tch8.npy --kd 30 --dist 1.0 --lr 0.001 --bs 16 --chunk 1000"
waitfree 9000; python train.py --name MG8_d192L2_e14 --cell mingru-H192 --layers 2 --hid 192 --seed 91 --epochs 14 $T8 > logs/MG8_d192L2_e14.log 2>&1
