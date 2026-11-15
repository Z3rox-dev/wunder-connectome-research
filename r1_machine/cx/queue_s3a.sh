#!/bin/bash
# Support box 3 (57091757, RTX 3090 Ti): seed replica of the market augmentation test on the large set. VAlxJ_s197 (--jit 0.2) vs VAlx_s197. Never stops any machine; never submits.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
K="--addvalid v1 --vrep 3 --sx 256,2048 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 197"
python train.py --name VAlxJ_s197 $K --jit 0.2 > logs/VAlxJ_s197.log 2>&1
python eval_mix.py VAlxJ_s197 > logs/jit3_eval.log 2>&1; python plots/regime4_v2.py VAlx_s197 VAlxJ_s197 > logs/jit3_regime.log 2>&1
echo S3A_DONE > logs/queue_s3a.out
