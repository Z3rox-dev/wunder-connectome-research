#!/bin/bash
# B-version of C15: second member (minGRU 3x160) on train+valid, then C-kernel package with MG9c_d192L2_e14_full. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python train.py --name MG8_d160L3_full --addvalid all --cell mingru-H160 --layers 3 --hid 160 --seed 153 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch8.npy --kd 30 --dist 1.0 --lr 0.001 > logs/MG8_d160L3_full.log 2>&1
python make_csub.py sub/BC15_mg2_full sub/B14_mingru192c_full runs/MG9c_d192L2_e14_full_last.pt runs/MG8_d160L3_full_last.pt > logs/BC15_build.log 2>&1 && cp sub/BC15_mg2_full.zip /workspace/submission_BC15_ckernel_mingru2_train_plus_valid.zip; echo BC15_DONE
