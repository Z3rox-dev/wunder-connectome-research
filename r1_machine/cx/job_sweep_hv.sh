#!/bin/bash
# 2026-11-06: hold->valid judge sweep of A-like student recipe knobs (ETT train-only teacher, no hold, seeds 300/400).
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
B="--addvalid all --vrep 0 --kdreg 0.5,0.5,0.5,2 --layers 2 --bs 16 --chunk 1000 --teacher /dev/shm/train_tchETT.npy --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --fast 1 --graph 1"
run2() { n=$1; shift; for s in 300 400; do /venv/main/bin/python train.py --name ${n}_s$s "$@" --seed $s > logs/${n}_s$s.log 2>&1 & sleep 45; done; }
run2 STA $B --cell mingru-H192 --hid 192 --epochs 14 --kd 30 --maskw data/train_pm.npy
run2 STA_E8 $B --cell mingru-H192 --hid 192 --epochs 8 --kd 30 --maskw data/train_pm.npy
wait
run2 STA_KD10 $B --cell mingru-H192 --hid 192 --epochs 14 --kd 10 --maskw data/train_pm.npy
run2 STA_H128 $B --cell mingru-H128 --hid 128 --epochs 14 --kd 30 --maskw data/train_pm.npy
wait
export CX_NOPIN=1
run2 STA_NOMASK $B --cell mingru-H192 --hid 192 --epochs 14 --kd 30
wait
echo SWEEPHV_FINISHED_20261106 >> logs/queue_lab.out
