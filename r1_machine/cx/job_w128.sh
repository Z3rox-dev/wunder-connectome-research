#!/bin/bash
# FEWER TRAINING ROUNDS test (user hypothesis: local gains = overfitting): train-only students of the train-only teacher ETT (STETT recipe) with
# --epochs $1, seeds "$2" (concurrent), vs STETT 14 ep on ALL valid (new period = pseudo-future). Names STETTE$1_s<seed>.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_NOPIN=1 CX_FASTSCAN=1
# iso-cost test: width 128 students (cost ~0.44x of H192): 4 x H128 vs 2 x H192 (STETT s96/s197)
X="--subset data/subset_all.npy --addvalid all --vrep 0 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H128 --layers 2 --hid 128 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchETT.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --fast 1 --graph 1"
for s in $1; do python train.py --name STW128_s$s $X --seed $s > logs/STW128_s$s.log 2>&1 & sleep 60; done; wait
echo W128_DONE >> logs/queue_lab.out
