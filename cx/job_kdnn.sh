#!/bin/bash
# 2026-11-05: KD students without front-end AND without slow context (--sx), ETT teacher, train-only, no hold. Compare with STKHNU (sx on).
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
X="--addvalid all --vrep 0 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchETT.npy --kd 30 --dist 1.0 --lr 0.001 --compile 1 --evals 2 --fast 1 --graph 1"
/venv/main/bin/python train.py --name STKHNN_s300 $X --seed 300 > logs/STKHNN_s300.log 2>&1 & sleep 60
/venv/main/bin/python train.py --name STKHNN_s400 $X --seed 400 > logs/STKHNN_s400.log 2>&1 &
wait; echo KDNN_FINISHED_20261105 >> logs/queue_lab.out
