#!/bin/bash
# 2026-11-06: complementary seeds of the exact RT70a recipe: A TK25 s300 (E8A), B TK15E s300 (LTA, sx); F-steps with original valid teachers.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
M="$C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2"
FA="$C --epochs 3 --lr 0.0002 --teacher /dev/shm/train_tchE8AO.npy --validonly all --vrep 1 --evals 1 --seed 7"
FB="$C --sx 256,2048 --epochs 3 --lr 0.0002 --teacher /dev/shm/train_tchLTAO.npy --validonly all --vrep 1 --evals 1 --seed 7"
case "$1" in
 A) /venv/main/bin/python train.py --name PATK25_s300 $M --teacher /dev/shm/train_tchE8A.npy --tick 1 --nb 25 --seed 300 > logs/PATK25_s300.log 2>&1
    /venv/main/bin/python train.py --name PARF2OTK25_s300 $FA --tick 1 --nb 25 --init runs/PATK25_s300_last.pt > logs/PARF2OTK25_s300.log 2>&1 ;;
 B) /venv/main/bin/python train.py --name QBTK15E_s300 $M --teacher /dev/shm/train_tchLTA.npy --sx 256,2048 --tick 3 --nb 15 --seed 300 > logs/QBTK15E_s300.log 2>&1
    /venv/main/bin/python train.py --name QBRF2OTK15E_s300 $FB --tick 3 --nb 15 --init runs/QBTK15E_s300_last.pt > logs/QBRF2OTK15E_s300.log 2>&1 ;;
esac
echo "RT82_JOB_$1_END_$(date +%s)" >> logs/rt82_queue.out
