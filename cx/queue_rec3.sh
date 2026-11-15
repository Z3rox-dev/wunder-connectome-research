#!/bin/bash
# Main box: recency proxy (train + V1 x3 -> V2): KD strength follow-up: VAk100_s96 (kd 100) and VAk60_s197 (kd 60 replica). Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name VAk100_s96 $H --kd 100 --seed 96 > logs/VAk100_s96.log 2>&1 &
sleep 120; python train.py --name VAk60_s197 $H --kd 60 --seed 197 > logs/VAk60_s197.log 2>&1 &
wait; echo REC3_DONE
