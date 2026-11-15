#!/bin/bash
# 2026-11-06: B-side recipe (no front-end, sx) with stronger KD (60/120) vs STKHNU (kd 30); ETT teacher, no hold. Max 3 concurrent.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
X="--addvalid all --vrep 0 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchETT.npy --dist 1.0 --lr 0.001 --compile 1 --evals 2 --fast 1 --graph 1"
nrun() { pgrep -fc "^/venv/main/bin/python train.py --name ST"; }
launch() { while [ $(nrun) -ge 3 ]; do sleep 20; done; n=$1; shift; /venv/main/bin/python train.py --name $n "$@" > logs/$n.log 2>&1 & sleep 45; }
for k in 60 120; do for s in 300 400; do launch STNUK${k}_s$s $X --kd $k --seed $s; done; done
wait; echo KDHI_FINISHED_20261106 >> logs/queue_lab.out
