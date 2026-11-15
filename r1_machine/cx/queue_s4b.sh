#!/bin/bash
# Support box 4: seed-300 replicas of the pending small-set tests (short slow context --sx 16,64; wider diff clamp --dclip 20) + large-set baseline/variant.
# Baselines VAkr_s300 (support-3) and VAlx_s300 (here) for paired comparisons. Never stops any machine; never submits.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
K="--addvalid v1 --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 300"
python train.py --name VAkrS16_s300 $K --sx 16,64 > logs/VAkrS16_s300.log 2>&1 &
sleep 60; python train.py --name VAkrDC20_s300 $K --dclip 20 > logs/VAkrDC20_s300.log 2>&1 &
sleep 60; python train.py --name VAlx_s300 $K --sx 256,2048 > logs/VAlx_s300.log 2>&1 &
wait
python eval_mix.py VAkrS16_s300 VAkrDC20_s300 VAlx_s300 > logs/s4b_eval.log 2>&1
echo S4B_DONE > logs/queue_s4b.out
