#!/bin/bash
# Multi-scale event counts (--hawk 1) on the U18 recipe, seed 96 paired with UT10_s96. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python train.py --name HK_s96 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --hawk 1 --seed 96 > logs/HK_s96.log 2>&1
python eval_mix.py HK_s96 UT10_s96 > logs/hawk_eval.log 2>&1; python paired_boot.py UT10_s96 HK_s96 > logs/hawk_boot.log 2>&1; echo HAWK_DONE
