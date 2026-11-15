#!/bin/bash
# Auxiliary self-supervised head predicting future feature deltas (1/8/64 rows), U18 recipe, seed 96 paired with UT10_s96. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --seed 96"
python train.py --name SSL01_s96 $B --ssl 0.1 > logs/SSL01_s96.log 2>&1 &
sleep 120; python train.py --name SSL03_s96 $B --ssl 0.3 > logs/SSL03_s96.log 2>&1 &
wait
python eval_mix.py SSL01_s96 SSL03_s96 UT10_s96 > logs/ssl_eval.log 2>&1; python paired_boot.py UT10_s96 SSL01_s96 SSL03_s96 > logs/ssl_boot.log 2>&1; echo SSL_DONE
