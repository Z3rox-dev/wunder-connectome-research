#!/bin/bash
# PATIENT distillation (Beyer 2022): same train-only students of ETT but 42 epochs (3x) with the schedule stretched; judged on ALL valid vs STETT 14 ep (.6932/.6937). One seed pair.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
X="--subset data/subset_all.npy --addvalid all --vrep 0 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs ${EP:-42} --maskw data/train_pm.npy --teacher /dev/shm/train_tchETT.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --fast 1 --graph 1"
python train.py --name ${N:-STETL}_s$1 $X --seed $1 > logs/${N:-STETL}_s$1.log 2>&1 || { echo LONG_FAIL_$1 >> logs/queue_lab.out; exit 1; }
echo LONG_DONE_$1 >> logs/queue_lab.out
