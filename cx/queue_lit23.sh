#!/bin/bash
# Main box free slot: T12HS_s197 replica (T12H + head skip; s96 gave valid +0.0003 holdout +0.0003). Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --hskip 1"
python train.py --name T12HS_s197 $H --teacher /dev/shm/train_tch12.npy --seed 197 > logs/T12HS_s197.log 2>&1
python eval_mix.py T12HS_s197 T12H_s197 > logs/lit23_eval.log 2>&1
python paired_boot.py T12H_s197 T12HS_s197 > logs/lit23_boot.log 2>&1; echo LIT23_DONE
