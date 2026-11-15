#!/bin/bash
set -e
cd /workspace/cx
export TORCHINDUCTOR_COMPILE_THREADS=1

echo "=== [1/4] Training PATK40_G3_s96 (14 epochs, teacher=tchG3A_oof) ==="
/venv/main/bin/python train.py --name PATK40_G3_s96 --hid 192 --layers 2 --cell mingru-H192 --drop 0 --epochs 14 --bs 16 --nb 40 --chunk 1000 --lr 0.001 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --seed 96 --teacher /dev/shm/train_tchG3A_oof.npy --kd 30.0 --addvalid all --evals 2 --dist 1.0 --unmix 1 --pmirror 0.5 --vrep 3 --hier 128 --sside 48 --subset data/subset_all.npy --vkd 1.0 --kdreg 0.5,0.5,0.5,2 --fast 1 --graph 1 --tick 5 --compile 1 > logs/PATK40_G3_s96.log 2>&1

echo "=== [2/4] F-Step PARF_G3B_TK40_s96 (3 epochs on validonly all) ==="
/venv/main/bin/python train.py --name PARF_G3B_TK40_s96 --hid 192 --layers 2 --cell mingru-H192 --drop 0 --epochs 3 --bs 16 --nb 40 --chunk 1000 --lr 0.0002 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --seed 7 --teacher /dev/shm/train_tchG3A_oof.npy --kd 30.0 --evals 1 --dist 1.0 --init runs/PATK40_G3_s96_last.pt --validonly all --unmix 1 --pmirror 0.5 --hier 128 --sside 48 --vkd 1.0 --kdreg 0.5,0.5,0.5,2 --fast 1 --graph 1 --tick 5 --compile 1 > logs/PARF_G3B_TK40_s96.log 2>&1

echo "=== [3/4] Training PATK40_G3_s197 (14 epochs, teacher=tchG3A_oof) ==="
/venv/main/bin/python train.py --name PATK40_G3_s197 --hid 192 --layers 2 --cell mingru-H192 --drop 0 --epochs 14 --bs 16 --nb 40 --chunk 1000 --lr 0.001 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --seed 197 --teacher /dev/shm/train_tchG3A_oof.npy --kd 30.0 --addvalid all --evals 2 --dist 1.0 --unmix 1 --pmirror 0.5 --vrep 3 --hier 128 --sside 48 --subset data/subset_all.npy --vkd 1.0 --kdreg 0.5,0.5,0.5,2 --fast 1 --graph 1 --tick 5 --compile 1 > logs/PATK40_G3_s197.log 2>&1

echo "=== [4/4] F-Step PARF_G3B_TK40_s197 (3 epochs on validonly all) ==="
/venv/main/bin/python train.py --name PARF_G3B_TK40_s197 --hid 192 --layers 2 --cell mingru-H192 --drop 0 --epochs 3 --bs 16 --nb 40 --chunk 1000 --lr 0.0002 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --seed 7 --teacher /dev/shm/train_tchG3A_oof.npy --kd 30.0 --evals 1 --dist 1.0 --init runs/PATK40_G3_s197_last.pt --validonly all --unmix 1 --pmirror 0.5 --hier 128 --sside 48 --vkd 1.0 --kdreg 0.5,0.5,0.5,2 --fast 1 --graph 1 --tick 5 --compile 1 > logs/PARF_G3B_TK40_s197.log 2>&1

echo "=== ALL PATK40_G3 DONE ==="

