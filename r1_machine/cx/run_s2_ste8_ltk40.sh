#!/bin/bash
set -e
cd /workspace/cx
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 TORCHINDUCTOR_COMPILE_THREADS=1

ln -sf /dev/shm/train_tchLTA.npy /dev/shm/train_tchLTA_v1.npy
ln -sf /dev/shm/xv_XV1M.npy /dev/shm/valid_tchLTA_v1.npy
ln -sf /dev/shm/train_tchLTA.npy /dev/shm/train_tchLTA_v2.npy
ln -sf /dev/shm/xv_XV2M.npy /dev/shm/valid_tchLTA_v2.npy

COMMON="--epochs 14 --lr 0.001 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --vrep 3 --evals 2 --compile 1 --graph 1 --fast 1 --tick 5 --nb 40"

echo "=== 1/2 STE8LTK40_s197 (addvalid v1 -> 100% OOF on V2, Side B sx 256,2048 Dual-Grid 40-bin, kd=30) ==="
python3 train.py --name STE8LTK40_s197 $COMMON --addvalid v1 --sx 256,2048 --teacher /dev/shm/train_tchLTA_v1.npy --seed 197 > logs/STE8LTK40_s197.log 2>&1
grep EVAL logs/STE8LTK40_s197.log

echo "=== 2/2 STE8V2LTK40_p_s197 (addvalid v2 -> 100% OOF on V1, Side B sx 256,2048 Dual-Grid 40-bin, kd=30) ==="
python3 train.py --name STE8V2LTK40_p_s197 $COMMON --addvalid v2 --sx 256,2048 --teacher /dev/shm/train_tchLTA_v2.npy --seed 197 > logs/STE8V2LTK40_p_s197.log 2>&1
grep EVAL logs/STE8V2LTK40_p_s197.log

echo "ALL S2 STE8LTK40 COMPLETE!"

