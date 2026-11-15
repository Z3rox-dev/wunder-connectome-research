#!/bin/bash
# Main box free slot: "patient teacher" test (Beyer et al. 2022: KD keeps improving with long schedules): T12H recipe x 28 epochs, seed 96 (pair T12H_s96). Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 28 --maskw data/train_pm.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name T12H_E28_s96 $H --teacher /dev/shm/train_tch12.npy --seed 96 > logs/T12H_E28_s96.log 2>&1
python eval_mix.py T12H_E28_s96 T12H_s96 > logs/lit21_eval.log 2>&1
python paired_boot.py T12H_s96 T12H_E28_s96 > logs/lit21_boot.log 2>&1; echo LIT21_DONE
