#!/bin/bash
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
until grep -q QBNU_FINISHED_20261105 logs/queue_lab.out; do sleep 30; done
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --compile 1 --fast 1 --graph 1"
M="$C --epochs 14 --lr 0.001 --teacher /dev/shm/train_tchLTA.npy --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2"
F="$C --epochs 3 --lr 0.0002 --teacher /dev/shm/train_tchLTARTK.npy --validonly all --vrep 1 --evals 1 --seed 7"
/venv/main/bin/python train.py --name QBNUTK15E_s96 $M --tick 3 --nb 15 --seed 96 > logs/QBNUTK15E_s96.log 2>&1
/venv/main/bin/python train.py --name QBNURFTK15E_s96 $F --tick 3 --nb 15 --init runs/QBNUTK15E_s96_last.pt > logs/QBNURFTK15E_s96.log 2>&1
echo QBNU2_FINISHED_20261105 >> logs/queue_lab.out
