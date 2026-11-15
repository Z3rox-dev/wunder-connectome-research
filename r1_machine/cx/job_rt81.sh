#!/bin/bash
# 2026-11-06: extra seeds of the exact RT70a recipe (A: PATK15E -> PARF2 with E8A teacher; B: QBTK25 -> QBRF2 with LTA teacher), F-steps with ORIGINAL valid teachers (.orig).
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
M="$C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2"
FA="$C --epochs 3 --lr 0.0002 --teacher /dev/shm/train_tchE8AO.npy --validonly all --vrep 1 --evals 1 --seed 7"
FB="$C --sx 256,2048 --epochs 3 --lr 0.0002 --teacher /dev/shm/train_tchLTAO.npy --validonly all --vrep 1 --evals 1 --seed 7"
case "$1" in
 A) /venv/main/bin/python train.py --name PATK15E_s300 $M --teacher /dev/shm/train_tchE8A.npy --tick 3 --nb 15 --seed 300 > logs/PATK15E_s300.log 2>&1
    /venv/main/bin/python train.py --name PARF2OTK15E_s300 $FA --tick 3 --nb 15 --init runs/PATK15E_s300_last.pt > logs/PARF2OTK15E_s300.log 2>&1 ;;
 B) /venv/main/bin/python train.py --name QBTK25_s300 $M --teacher /dev/shm/train_tchLTA.npy --sx 256,2048 --tick 1 --nb 25 --seed 300 > logs/QBTK25_s300.log 2>&1
    /venv/main/bin/python train.py --name QBRF2OTK25_s300 $FB --tick 1 --nb 25 --init runs/QBTK25_s300_last.pt > logs/QBRF2OTK25_s300.log 2>&1 ;;
 R) /venv/main/bin/python train.py --name PARF2OTK15E_s96 $FA --tick 3 --nb 15 --init runs/PATK15E_s96_last.pt > logs/PARF2OTK15E_s96.log 2>&1 ;;
esac
echo "RT81_JOB_$1_END_$(date +%s)" >> logs/rt81_queue.out
