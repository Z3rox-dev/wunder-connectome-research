#!/bin/bash
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
until grep -q "DONE best" logs/STKH_s300.log && grep -q "DONE best" logs/STKH_s400.log; do sleep 30; done
X="--addvalid all --vrep 0 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchETT.npy --kd 30 --dist 0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --fast 1 --graph 0"
/venv/main/bin/python train.py --name STKHR_s400 $X --seed 400 > logs/STKHR_s400.log 2>&1
echo KDHR2_FINISHED_20261105 >> logs/queue_lab.out
