#!/bin/bash
# 2026-11-05: no-front-end twin of RT70a's third B model (LX_s96 -> LX_s96FTK15E), old tch12R2 lineage.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --compile 1 --fast 1 --graph 1 --teacher /dev/shm/train_tch12R2.npy --nb 15"
/venv/main/bin/python train.py --name LXNU_s197 $C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 0 --seed 197 > logs/LXNU_s197.log 2>&1
/venv/main/bin/python train.py --name LXNU_s197FTK15E $C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7 --tick 3 --init runs/LXNU_s197_last.pt > logs/LXNU_s197FTK15E.log 2>&1
echo LXNU197_FINISHED_20261105 >> logs/queue_lab.out
