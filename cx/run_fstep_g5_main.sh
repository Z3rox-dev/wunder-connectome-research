#!/bin/bash
set -e
cd /workspace/cx
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 TORCHINDUCTOR_COMPILE_THREADS=1

ln -sf /dev/shm/train_tchE8ATK.npy /dev/shm/train_tchG5A_oof.npy
ln -sf /dev/shm/train_tchLTA.npy /dev/shm/train_tchG5B_oof.npy

COMMON="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1 --fast 1"

echo "=== 1/6 PARF_G5_TK40_s96 (using PATK40_s96_last.pt!) ==="
/venv/main/bin/python train.py --name PARF_G5_TK40_s96 $COMMON --teacher /dev/shm/train_tchG5A_oof.npy --tick 5 --nb 40 --init runs/PATK40_s96_last.pt --seed 96 > logs/PARF_G5_TK40_s96.log 2>&1
grep EVAL logs/PARF_G5_TK40_s96.log

echo "=== 2/6 PARF_G5_TK40E_s197 ==="
/venv/main/bin/python train.py --name PARF_G5_TK40E_s197 $COMMON --teacher /dev/shm/train_tchG5A_oof.npy --tick 5 --nb 40 --init runs/PATK40E_s197_last.pt --seed 197 > logs/PARF_G5_TK40E_s197.log 2>&1
grep EVAL logs/PARF_G5_TK40E_s197.log

echo "=== 3/6 PARF_G5_TK40E_s300 ==="
/venv/main/bin/python train.py --name PARF_G5_TK40E_s300 $COMMON --teacher /dev/shm/train_tchG5A_oof.npy --tick 5 --nb 40 --init runs/PATK40E_s300_last.pt --seed 300 > logs/PARF_G5_TK40E_s300.log 2>&1
grep EVAL logs/PARF_G5_TK40E_s300.log

echo "=== 4/6 PARF_G5_TK15E_s96 ==="
/venv/main/bin/python train.py --name PARF_G5_TK15E_s96 $COMMON --teacher /dev/shm/train_tchG5A_oof.npy --tick 3 --nb 15 --init runs/PATK15E_s96_last.pt --seed 96 > logs/PARF_G5_TK15E_s96.log 2>&1
grep EVAL logs/PARF_G5_TK15E_s96.log

echo "=== 5/6 PARF_G5_TK25_s197 ==="
/venv/main/bin/python train.py --name PARF_G5_TK25_s197 $COMMON --teacher /dev/shm/train_tchG5A_oof.npy --tick 1 --nb 25 --init runs/PATK25_s197_last.pt --seed 197 > logs/PARF_G5_TK25_s197.log 2>&1
grep EVAL logs/PARF_G5_TK25_s197.log

echo "=== 6/6 LXRF_G5_s96 ==="
/venv/main/bin/python train.py --name LXRF_G5_s96 $COMMON --teacher /dev/shm/train_tchG5B_oof.npy --sx 256,2048 --hskip 3 --nb 15 --init runs/LX_s96_last.pt --seed 96 > logs/LXRF_G5_s96.log 2>&1
grep EVAL logs/LXRF_G5_s96.log

echo "MAIN 6 G5 F-STEPS COMPLETE!"

