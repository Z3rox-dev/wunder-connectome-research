#!/bin/bash
# Seed-197 replicas of the decoded-price runs (pair with UT10_s197). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --seed 197"
python train.py --name PL1_s197 $B --plr 1 > logs/PL1_s197.log 2>&1 &
sleep 120; python train.py --name PL2_s197 $B --plr 2 > logs/PL2_s197.log 2>&1 &
wait
python eval_mix.py PL1_s197 PL2_s197 UT10_s197 > logs/plr197_eval.log 2>&1; python paired_boot.py UT10_s197 PL1_s197 PL2_s197 > logs/plr197_boot.log 2>&1; echo PLR197_DONE
