#!/bin/bash
# Support box 3 (2nd slot): seed replica of the market augmentation test on the small-tick set. VAkrJ_s197 (--jit 0.2) vs VAkr_s197. Never stops any machine; never submits.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
K="--addvalid v1 --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 197"
python train.py --name VAkrJ_s197 $K --jit 0.2 > logs/VAkrJ_s197.log 2>&1
python eval_mix.py VAkrJ_s197 > logs/jit4_eval.log 2>&1; python plots/regime4_v2.py VAkr_s197 VAkrJ_s197 > logs/jit4_regime.log 2>&1
echo S3B_DONE > logs/queue_s3b.out
