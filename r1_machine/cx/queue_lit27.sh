#!/bin/bash
# Main box: T12HN_s300 (4th narrow seed) after the BV3F fine-tunes -> 4-member narrow ensemble study (valid score + C-kernel timing). Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until [ -f runs/BV3F_T12H_s400_last.pt ]; do sleep 60; done
H="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 32 --hier 96"
python train.py --name T12HN_s300 $H --teacher /dev/shm/train_tch12.npy --seed 300 > logs/T12HN_s300.log 2>&1
echo LIT27_DONE
