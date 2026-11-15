#!/bin/bash
# HYPOTHESIS: the RB gain shrinks with valid in training (+.0016 train-only teacher -> +.0004 with V1) because rba .5 replaces half of the RECENT valid labels
# by out-of-period lookahead predictions. Test: RB on train sequences only, raw labels on V1 (valid_rbY.npy -> valid_y.npy, train_rbY -> train_rb5).
# Production-proxy members RBFY (LE8F recipe + --rblab data/train_rbY.npy --rba .5, --graph 1) seeds 500/600/197. Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
ln -sf train_rb5.npy data/train_rbY.npy; ln -sf valid_y.npy data/valid_rbY.npy
./queue_lab.sh RBFY 0 "--epochs 8 --rblab data/train_rbY.npy --rba 0.5 --graph 1" 500 &
sleep 60
./queue_lab.sh RBFY 0 "--epochs 8 --rblab data/train_rbY.npy --rba 0.5 --graph 1" 600 &
wait
./queue_lab.sh RBFY 0 "--epochs 8 --rblab data/train_rbY.npy --rba 0.5 --graph 1" 197
echo RBFY3_DONE >> logs/queue_lab.out
