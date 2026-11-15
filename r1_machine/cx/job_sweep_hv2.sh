#!/bin/bash
# 2026-11-06: hold->valid sweep queue, max 3 concurrent training processes.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
B="--addvalid all --vrep 0 --kdreg 0.5,0.5,0.5,2 --layers 2 --bs 16 --chunk 1000 --teacher /dev/shm/train_tchETT.npy --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --fast 1 --graph 1"
M192="--cell mingru-H192 --hid 192"
nrun() { pgrep -fc "^/venv/main/bin/python train.py --name ST"; }
launch() { while [ $(nrun) -ge 3 ]; do sleep 20; done; n=$1; shift; /venv/main/bin/python train.py --name $n "$@" > logs/$n.log 2>&1 & sleep 45; }
launch STA_s400 $B $M192 --epochs 14 --kd 30 --maskw data/train_pm.npy --seed 400
for s in 300 400; do launch STA_KD10_s$s $B $M192 --epochs 14 --kd 10 --maskw data/train_pm.npy --seed $s; done
for s in 300 400; do launch STA_H128_s$s $B --cell mingru-H128 --hid 128 --epochs 14 --kd 30 --maskw data/train_pm.npy --seed $s; done
for s in 300 400; do CX_NOPIN=1 launch STA_NOMASK_s$s $B $M192 --epochs 14 --kd 30 --seed $s; done
wait
echo SWEEPHV2_FINISHED_20261106 >> logs/queue_lab.out
