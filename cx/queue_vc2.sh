#!/bin/bash
# Main box (after REC3): more fold-V2 models for a stronger recency-aware teacher: VCk60_s300 / VCk60_s400 = T12H on train + V2 x3, kd 60. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q REC3_DONE logs/queue_rec3.out 2>/dev/null; do sleep 120; done
A="--addvalid v2 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 60 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name VCk60_s300 $A --seed 300 > logs/VCk60_s300.log 2>&1 &
sleep 120; python train.py --name VCk60_s400 $A --seed 400 > logs/VCk60_s400.log 2>&1 &
wait; echo VC2_DONE
