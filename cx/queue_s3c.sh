#!/bin/bash
# Support box 3: third seed for the per-sequence Pearson loss test on the small-tick set: VAkr_s300 (baseline) + VAkrSC_s300 (--seqcorr 1.0). Never stops any machine; never submits.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
K="--addvalid v1 --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 300"
python train.py --name VAkr_s300 $K > logs/VAkr_s300.log 2>&1 &
sleep 90; python train.py --name VAkrSC_s300 $K --seqcorr 1.0 > logs/VAkrSC_s300.log 2>&1 &
wait
python eval_mix.py VAkr_s300 VAkrSC_s300 > logs/sc3_eval.log 2>&1; python plots/regime4_v2.py VAkr_s300 VAkrSC_s300 > logs/sc3_regime.log 2>&1
echo S3C_DONE > logs/queue_s3c.out
