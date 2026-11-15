#!/bin/bash
# B-version of U17: UM_s96 / UM_s197 recipes (minGRU + unmix, teacher9) on train+valid, then C-kernel package. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--addvalid all --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch9.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1"
python train.py --name UM_s96_full $B --seed 96 > logs/UM_s96_full.log 2>&1 & sleep 300
python train.py --name UM_s197_full $B --seed 197 > logs/UM_s197_full.log 2>&1 &
wait
python make_csub2.py sub/BU17_um2_full sub/B14_mingru192c_full runs/UM_s96_full_last.pt runs/UM_s197_full_last.pt > logs/BU17_build.log 2>&1 && cp sub/BU17_um2_full.zip /workspace/submission_BU17_ckernel_unmix2_train_plus_valid.zip; echo BU17_DONE
