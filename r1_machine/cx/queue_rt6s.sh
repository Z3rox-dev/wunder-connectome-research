#!/bin/bash
# Support box 2: LXH s300/s400 (final-recipe large set with HP07 params + LGR teacher) for RT6. Never stops any machine; never submits.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,3 --kd 20 --sx 128,1024 --wd 0.03 --hier 96 --mse 0.05 --dist 1.0 --lr 0.001 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12R2.npy --unmix 1 --sside 48"
python train.py --name LXH2_s300 $B --seed 300 > logs/LXH2_s300.log 2>&1 &
sleep 90; python train.py --name LXH2_s400 $B --seed 400 > logs/LXH2_s400.log 2>&1 &
wait; echo RT6S_DONE > logs/queue_rt6s.out
