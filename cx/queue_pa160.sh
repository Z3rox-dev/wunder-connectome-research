#!/bin/bash
# speculative A-side production students of width 160 (PA recipe, teacher E8A, all valid x3, --graph 1): PA160 s96/s197/s300, for a possible
# A = 3 x 160 package if the local chain shows 3 x 160 > 2 x 192 (job_a3w on s2). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
A="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H160 --layers 2 --hid 160 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchE8A.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1"
python train.py --name PA160_s96 $A --seed 96 > logs/PA160_s96.log 2>&1 &
sleep 60
python train.py --name PA160_s197 $A --seed 197 > logs/PA160_s197.log 2>&1 &
wait
python train.py --name PA160_s300 $A --seed 300 > logs/PA160_s300.log 2>&1
echo PA160_DONE >> logs/queue_lab.out
