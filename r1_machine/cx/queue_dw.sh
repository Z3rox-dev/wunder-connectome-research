#!/bin/bash
# Domain-adaptive sequence weighting (train vs V1 classifier, data/train_seqw.npy): full and sqrt-tempered weights, U18 recipe (teacher10, unmix), seed 96 paired with UT10_s96. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --seed 96 --seqw data/train_seqw.npy"
python train.py --name DW1_s96 $B --seqwpow 1.0 > logs/DW1_s96.log 2>&1 &
sleep 120; python train.py --name DW05_s96 $B --seqwpow 0.5 > logs/DW05_s96.log 2>&1 &
wait
python eval_mix.py DW1_s96 DW05_s96 UT10_s96 > logs/dw_eval.log 2>&1; python paired_boot.py UT10_s96 DW1_s96 DW05_s96 > logs/dw_boot.log 2>&1; echo DW_DONE
