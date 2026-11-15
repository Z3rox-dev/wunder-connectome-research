#!/bin/bash
# BU19 (requested by the user 2026-10-17): third teacher10 student on train+valid (seed 300), then C-kernel package with UT10_s96_full + UT10_s197_full. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python train.py --name UT10_s300_full --addvalid all --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --seed 300 > logs/UT10_s300_full.log 2>&1
python make_csub2.py sub/BU19_t10x3_full sub/B14_mingru192c_full runs/UT10_s96_full_last.pt runs/UT10_s197_full_last.pt runs/UT10_s300_full_last.pt > logs/BU19_build.log 2>&1 && cp sub/BU19_t10x3_full.zip /workspace/submission_BU19_ckernel_unmix_t10x3_train_plus_valid.zip; echo BU19_DONE
