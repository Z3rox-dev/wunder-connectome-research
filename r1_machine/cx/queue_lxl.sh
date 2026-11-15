#!/bin/bash
# Main box: LARGE-TICK SET v2 "LXL" = all train + valid x3 + R2 teacher + kdreg .5,.5,.5,2 + LONGER memory --sx 1024,8192 (best large-tick proxy: +.0024/+.0066 over VA, 2 seeds). s96/s197 here, s300/s400 on support. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 1024,8192 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name LXL_s96 $H --seed 96 > logs/LXL_s96.log 2>&1 &
sleep 120; python train.py --name LXL_s197 $H --seed 197 > logs/LXL_s197.log 2>&1 &
wait; echo LXLM_DONE
