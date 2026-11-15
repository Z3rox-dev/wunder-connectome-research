#!/bin/bash
# Main box: learning-rate retune of the T12H recipe (lr 1e-3 inherited from older recipes, never swept): lr 7e-4 and 1.4e-3, seed 96, pair T12H_s96. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128"
python train.py --name T12H_lr07_s96 $H --lr 0.0007 --teacher /dev/shm/train_tch12.npy --seed 96 > logs/T12H_lr07_s96.log 2>&1 &
sleep 120; python train.py --name T12H_lr14_s96 $H --lr 0.0014 --teacher /dev/shm/train_tch12.npy --seed 96 > logs/T12H_lr14_s96.log 2>&1 &
wait
python eval_mix.py T12H_lr07_s96 T12H_lr14_s96 T12H_s96 > logs/lit25_eval.log 2>&1
python paired_boot.py T12H_s96 T12H_lr07_s96 T12H_lr14_s96 > logs/lit25_boot.log 2>&1; echo LIT25_DONE
