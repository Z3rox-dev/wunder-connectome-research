#!/bin/bash
# RT7 = A BV3GF_T12H_s96/s197 + B LXW x4: final large set = HP07 params WITHOUT sx, trained with RANDOM WINDOWS (win 1000 burn 300, 64/step) on all data
# (train + valid x3, teacher tch12R2). Proxy: HPW1k vs HP07 normal +.0011 large tick (4/5 seeds). LXW3_s96/s197 here, s300/s400 on support-2 (queue_rt7s.sh).
# Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,3 --kd 20 --wd 0.03 --hier 96 --mse 0.05 --dist 1.0 --lr 0.001 --cell mingru-H192 --layers 3 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12R2.npy --unmix 1 --sside 48 --win 1000 --burn 300 --wbs 64 --compile 1 --evals 4"
python train.py --name LXW3_s300 $B --seed 300 > logs/LXW3_s300.log 2>&1 &
sleep 90; python train.py --name LXW3_s400 $B --seed 400 > logs/LXW3_s400.log 2>&1 &
wait; echo RT8S_DONE > logs/queue_rt8s.out
