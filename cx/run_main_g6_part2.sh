#!/bin/bash
set -e
cd /workspace/cx
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 TORCHINDUCTOR_COMPILE_THREADS=1

scp -o StrictHostKeyChecking=no -P 35988 root@ssh6.vast.ai:/workspace/cx/runs/STE8LTK40_s300_last.pt /workspace/cx/runs/

COMMON="--epochs 14 --lr 0.001 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --vrep 3 --evals 2 --compile 1 --graph 1 --fast 1"

echo "=== 1/6 STE8TK40_s300 (addvalid v1 -> 100% OOF on V2, Side A 40-bin, kd=30) ==="
/venv/main/bin/python train.py --name STE8TK40_s300 $COMMON --tick 5 --nb 40 --addvalid v1 --teacher data/train_tchE8.npy --seed 300 > logs/STE8TK40_s300.log 2>&1
grep EVAL logs/STE8TK40_s300.log

echo "=== 2/6 STE8V2TK40_p_s300 (addvalid v2 -> 100% OOF on V1, Side A 40-bin, kd=30) ==="
/venv/main/bin/python train.py --name STE8V2TK40_p_s300 $COMMON --tick 5 --nb 40 --addvalid v2 --teacher /dev/shm/train_tchE8_v2.npy --seed 300 > logs/STE8V2TK40_p_s300.log 2>&1
grep EVAL logs/STE8V2TK40_p_s300.log

echo "=== 3/6 STE8TK25_s197 (addvalid v1 -> 100% OOF on V2, Side A 25-bin, kd=30) ==="
/venv/main/bin/python train.py --name STE8TK25_s197 $COMMON --tick 1 --nb 25 --addvalid v1 --teacher data/train_tchE8.npy --seed 197 > logs/STE8TK25_s197.log 2>&1
grep EVAL logs/STE8TK25_s197.log

echo "=== 4/6 STE8V2TK25_p_s197 (addvalid v2 -> 100% OOF on V1, Side A 25-bin, kd=30) ==="
/venv/main/bin/python train.py --name STE8V2TK25_p_s197 $COMMON --tick 1 --nb 25 --addvalid v2 --teacher /dev/shm/train_tchE8_v2.npy --seed 197 > logs/STE8V2TK25_p_s197.log 2>&1
grep EVAL logs/STE8V2TK25_p_s197.log

echo "=== 5/6 STE8LTK25_s197 (addvalid v1 -> 100% OOF on V2, Side B sx 256,2048 25-bin, kd=30) ==="
/venv/main/bin/python train.py --name STE8LTK25_s197 $COMMON --tick 1 --nb 25 --addvalid v1 --sx 256,2048 --teacher /dev/shm/train_tchLTA_v1.npy --seed 197 > logs/STE8LTK25_s197.log 2>&1
grep EVAL logs/STE8LTK25_s197.log

echo "=== 6/6 STE8V2LTK25_p_s197 (addvalid v2 -> 100% OOF on V1, Side B sx 256,2048 25-bin, kd=30) ==="
/venv/main/bin/python train.py --name STE8V2LTK25_p_s197 $COMMON --tick 1 --nb 25 --addvalid v2 --sx 256,2048 --teacher /dev/shm/train_tchLTA_v2.npy --seed 197 > logs/STE8V2LTK25_p_s197.log 2>&1
grep EVAL logs/STE8V2LTK25_p_s197.log

echo "ALL MAIN G6 PART 2 COMPLETE!"

