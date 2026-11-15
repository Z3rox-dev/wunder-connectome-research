#!/bin/bash
# Main box: LOCAL RECENCY PROXY (train + V1 -> judge on V2, which reproduced the site direction for BV3 / BV3FL).
# VAF_s96 = VA_s96 fine-tuned on V1 only with KD (3 ep, lr 2e-4) = local analog of BV3F; VA5_s96 = train + V1 x5. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --seed 96"
python train.py --name VAF_s96 $A --validonly true --epochs 3 --lr 0.0002 --init runs/VA_s96_last.pt > logs/VAF_s96.log 2>&1
python train.py --name VA5_s96 $A --addvalid v1 --vrep 5 --epochs 14 --lr 0.001 > logs/VA5_s96.log 2>&1
python eval_mix.py VAF_s96 VA5_s96 VA_s96 T12H_s96 > logs/rec1_eval.log 2>&1
python paired_boot.py VA_s96 VAF_s96 VA5_s96 > logs/rec1_boot.log 2>&1; python paired_boot.py T12H_s96 VAF_s96 VA5_s96 > logs/rec1_boot2.log 2>&1; echo REC1_DONE
