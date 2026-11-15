#!/bin/bash
# LSTM 1x256 student of teacher10 with unmix (second diversity candidate). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python train.py --name LU10_lstm256 --cell lstm --layers 1 --hid 256 --seed 96 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 > logs/LU10_lstm256.log 2>&1
echo LSTM10_DONE
