#!/bin/bash
# local CHAIN test, label members: RBF05 (LE8F recipe = train + V1x3, kd 0, 8 ep, RB rba .5 on train and V1) seeds 300/400, --graph 1. Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
./queue_lab.sh RBF05 0 "--epochs 8 --rblab data/train_rb5.npy --rba 0.5 --graph 1" 300 &
sleep 60
./queue_lab.sh RBF05 0 "--epochs 8 --rblab data/train_rb5.npy --rba 0.5 --graph 1" 400 &
wait
echo RBF2_DONE >> logs/queue_lab.out
