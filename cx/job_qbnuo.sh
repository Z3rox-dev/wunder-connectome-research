#!/bin/bash
# 2026-11-05: redo F-step of no-front-end B students with the ORIGINAL F-step valid teacher (valid_tchLTARTK.orig = the one RT70a's B students used).
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --compile 1 --fast 1 --graph 1"
F="$C --epochs 3 --lr 0.0002 --teacher /dev/shm/train_tchLTAO.npy --validonly all --vrep 1 --evals 1 --seed 7"
/venv/main/bin/python train.py --name QBNUOFTK25_s197 $F --tick 1 --nb 25 --init runs/QBNUTK25_s197_last.pt > logs/QBNUOFTK25_s197.log 2>&1 & sleep 40
/venv/main/bin/python train.py --name QBNUOFTK15E_s96 $F --tick 3 --nb 15 --init runs/QBNUTK15E_s96_last.pt > logs/QBNUOFTK15E_s96.log 2>&1 &
wait; echo QBNUO_FINISHED_20261105 >> logs/queue_lab.out
