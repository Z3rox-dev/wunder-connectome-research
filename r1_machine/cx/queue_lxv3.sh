#!/bin/bash
# Main box: large-set v3 candidates (proxy train + V1 x3, judge large-tick V2): VAsxLL_s96/s197 = sx 2048,16384 + kdreg .5,.5,.5,2. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H="--addvalid v1 --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 2048,16384 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name VAsxLL_s96 $H --seed 96 > logs/VAsxLL_s96.log 2>&1 &
sleep 120; python train.py --name VAsxLL_s197 $H --seed 197 > logs/VAsxLL_s197.log 2>&1 &
wait; echo LXV3_DONE
