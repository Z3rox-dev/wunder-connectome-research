#!/bin/bash
set -e
cd /workspace/cx
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 TORCHINDUCTOR_COMPILE_THREADS=1

rm -f /dev/shm/train_tchG4A_oof.npy /dev/shm/train_tchG4B_oof.npy
cp -n /workspace/cx/data/train_tchLTA.npy /dev/shm/train_tchLTA.npy || true
cp -n /workspace/cx/data/valid_tchLTA.npy /dev/shm/valid_tchLTA.npy || true
ln -sf /dev/shm/train_tchLTA.npy /dev/shm/train_tchG4B_oof.npy
ln -sf /dev/shm/train_tchG4B_oof.npy /workspace/cx/data/train_tchG4B_oof.npy
ln -sf /dev/shm/valid_tchG4B_oof.npy /workspace/cx/data/valid_tchG4B_oof.npy

COMMON14="--addvalid all --vrep 3 --subset data/subset_all.npy --epochs 14 --lr 0.001 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 2 --compile 1 --graph 1 --fast 1"
COMMON3="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1 --fast 1"

echo "=== STEP 1: Train QBTK40E_s300 (14 ep on train_tchLTA + subset_all) + QBRF_G4_TK40E_s300 (3 ep on tchG4B_oof) ==="
python3 train.py --name QBTK40E_s300 $COMMON14 --teacher /dev/shm/train_tchLTA.npy --sx 256,2048 --tick 5 --nb 40 --seed 300 > logs/QBTK40E_s300.log 2>&1
grep EVAL logs/QBTK40E_s300.log
python3 train.py --name QBRF_G4_TK40E_s300 $COMMON3 --teacher /dev/shm/train_tchG4B_oof.npy --sx 256,2048 --tick 5 --nb 40 --init runs/QBTK40E_s300_last.pt --seed 300 > logs/QBRF_G4_TK40E_s300.log 2>&1
grep EVAL logs/QBRF_G4_TK40E_s300.log

echo "=== STEP 2: Train QBTK25_s300 (14 ep on train_tchLTA + subset_all) + QBRF_G4_TK25_s300 (3 ep on tchG4B_oof) ==="
python3 train.py --name QBTK25_s300 $COMMON14 --teacher /dev/shm/train_tchLTA.npy --sx 256,2048 --tick 1 --nb 25 --seed 300 > logs/QBTK25_s300.log 2>&1
grep EVAL logs/QBTK25_s300.log
python3 train.py --name QBRF_G4_TK25_s300 $COMMON3 --teacher /dev/shm/train_tchG4B_oof.npy --sx 256,2048 --tick 1 --nb 25 --init runs/QBTK25_s300_last.pt --seed 300 > logs/QBRF_G4_TK25_s300.log 2>&1
grep EVAL logs/QBRF_G4_TK25_s300.log

echo "ALL S2 G4 STUDENTS COMPLETE!"
