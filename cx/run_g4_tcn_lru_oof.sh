#!/bin/bash
set -e
cd /workspace/cx
export TORCHINDUCTOR_COMPILE_THREADS=1

echo "=== [1/4] Training LE8FTCNATK40_s300 (addvalid v1 -> OOF on V2) ==="
/venv/main/bin/python train.py --name LE8FTCNATK40_s300 --addvalid v1 --vrep 3 --cell tcn --layers 11 --hid 256 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher "" --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 1 --fast 1 --graph 1 --sx 256,2048 --tick 5 --nb 40 --seed 300 > logs/LE8FTCNATK40_s300.log 2>&1

echo "=== [2/4] Training LE8V2TCNATK40_s300 (addvalid v2 -> OOF on V1) ==="
/venv/main/bin/python train.py --name LE8V2TCNATK40_s300 --addvalid v2 --vrep 3 --cell tcn --layers 11 --hid 256 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher "" --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 1 --fast 1 --graph 1 --sx 256,2048 --tick 5 --nb 40 --seed 300 > logs/LE8V2TCNATK40_s300.log 2>&1

echo "=== [3/4] Training LE8FLRUTK40_s300 (addvalid v1 -> OOF on V2) ==="
/venv/main/bin/python train.py --name LE8FLRUTK40_s300 --addvalid v1 --vrep 3 --cell lru-N128 --layers 3 --hid 256 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher "" --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 0 --evals 1 --fast 1 --graph 1 --sx 256,2048 --tick 5 --nb 40 --seed 300 > logs/LE8FLRUTK40_s300.log 2>&1

echo "=== [4/4] Training LE8V2LRUTK40_s300 (addvalid v2 -> OOF on V1) ==="
/venv/main/bin/python train.py --name LE8V2LRUTK40_s300 --addvalid v2 --vrep 3 --cell lru-N128 --layers 3 --hid 256 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher "" --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 0 --evals 1 --fast 1 --graph 1 --sx 256,2048 --tick 5 --nb 40 --seed 300 > logs/LE8V2LRUTK40_s300.log 2>&1

echo "=== ALL G4 OOF TCN+LRU DONE ==="

