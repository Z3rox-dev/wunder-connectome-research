#!/bin/bash
# Main box free slot: T12H_s600 (6th teacher12 HIER student, ensemble member choice). Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name T12H_s600 $H --teacher /dev/shm/train_tch12.npy --seed 600 > logs/T12H_s600.log 2>&1
python eval_mix.py T12H_s600 T12H_s96 T12H_s400 > logs/lit20_eval.log 2>&1; echo LIT20_DONE
