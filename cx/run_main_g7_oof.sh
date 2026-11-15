#!/bin/bash
set -e
cd /workspace/cx
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 TORCHINDUCTOR_COMPILE_THREADS=1

ln -sf /dev/shm/train_tchLTA.npy /dev/shm/train_tchLTA_v1.npy
ln -sf /dev/shm/xv_XV1M.npy /dev/shm/valid_tchLTA_v1.npy
ln -sf /dev/shm/train_tchLTA.npy /dev/shm/train_tchLTA_v2.npy
ln -sf /dev/shm/xv_XV2M.npy /dev/shm/valid_tchLTA_v2.npy
ln -sf /workspace/cx/data/train_tchE8.npy /dev/shm/train_tchE8_v2.npy
ln -sf /dev/shm/xv_XV2M.npy /dev/shm/valid_tchE8_v2.npy

COMMON="--epochs 14 --lr 0.001 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --vrep 3 --evals 2 --compile 1 --graph 1 --fast 1"

echo "=== 1/6 STE8LTK15E_s96 (addvalid v1 -> 100% OOF on V2, Side B sx 256,2048 15-bin tick 3, kd=30) ==="
/venv/main/bin/python train.py --name STE8LTK15E_s96 $COMMON --tick 3 --nb 15 --addvalid v1 --sx 256,2048 --teacher /dev/shm/train_tchLTA_v1.npy --seed 96 > logs/STE8LTK15E_s96.log 2>&1
grep EVAL logs/STE8LTK15E_s96.log

echo "=== 2/6 STE8LTK15E_s197 (addvalid v1 -> 100% OOF on V2, Side B sx 256,2048 15-bin tick 3, kd=30) ==="
/venv/main/bin/python train.py --name STE8LTK15E_s197 $COMMON --tick 3 --nb 15 --addvalid v1 --sx 256,2048 --teacher /dev/shm/train_tchLTA_v1.npy --seed 197 > logs/STE8LTK15E_s197.log 2>&1
grep EVAL logs/STE8LTK15E_s197.log

echo "=== 3/6 STE8V2TK15E_p_s96 (addvalid v2 -> 100% OOF on V1, Side A 15-bin tick 3, kd=30) ==="
/venv/main/bin/python train.py --name STE8V2TK15E_p_s96 $COMMON --tick 3 --nb 15 --addvalid v2 --teacher /dev/shm/train_tchE8_v2.npy --seed 96 > logs/STE8V2TK15E_p_s96.log 2>&1
grep EVAL logs/STE8V2TK15E_p_s96.log

echo "=== 4/6 STE8V2TK15E_p_s197 (addvalid v2 -> 100% OOF on V1, Side A 15-bin tick 3, kd=30) ==="
/venv/main/bin/python train.py --name STE8V2TK15E_p_s197 $COMMON --tick 3 --nb 15 --addvalid v2 --teacher /dev/shm/train_tchE8_v2.npy --seed 197 > logs/STE8V2TK15E_p_s197.log 2>&1
grep EVAL logs/STE8V2TK15E_p_s197.log

echo "=== 5/6 STE8V2LTK15E_p_s96 (addvalid v2 -> 100% OOF on V1, Side B sx 256,2048 15-bin tick 3, kd=30) ==="
/venv/main/bin/python train.py --name STE8V2LTK15E_p_s96 $COMMON --tick 3 --nb 15 --addvalid v2 --sx 256,2048 --teacher /dev/shm/train_tchLTA_v2.npy --seed 96 > logs/STE8V2LTK15E_p_s96.log 2>&1
grep EVAL logs/STE8V2LTK15E_p_s96.log

echo "=== 6/6 STE8V2LTK15E_p_s197 (addvalid v2 -> 100% OOF on V1, Side B sx 256,2048 15-bin tick 3, kd=30) ==="
/venv/main/bin/python train.py --name STE8V2LTK15E_p_s197 $COMMON --tick 3 --nb 15 --addvalid v2 --sx 256,2048 --teacher /dev/shm/train_tchLTA_v2.npy --seed 197 > logs/STE8V2LTK15E_p_s197.log 2>&1
grep EVAL logs/STE8V2LTK15E_p_s197.log

echo "ALL MAIN G7 15-BIN OOF TEACHERS COMPLETE!"

