#!/bin/bash
# AB_grublock2 (full GRU in block = KO baseline) now; KO_allinput rerun when memory frees. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T8="--maskw data/train_pm.npy --teacher data/train_tch8.npy --kd 30 --dist 1.0 --lr 0.001 --bs 16 --chunk 1000 --epochs 14 --layers 2 --hid 192"
waitfree 7000; python train.py --name AB_grublock2 $T8 --cell mingru-H192-g1 --seed 101 > logs/AB_grublock2.log 2>&1 & sleep 900
waitfree 8000; python train.py --name KO_allinput $T8 --cell mingru-H192-g1-i1-n0 --seed 113 > logs/KO_allinput.log 2>&1 &
wait; echo KO2_DONE
