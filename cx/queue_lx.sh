#!/bin/bash
# Main box: LARGE-TICK SET for the regime-routed package: LX = BV3KF recipe (all train + valid x3, strong recency teacher R2, kdreg .5,.5,.5,2) + long-memory context --sx 256,2048. Used only on large-tick sequences (no valid fine-tune: it hurt large tick in the proxy). s96/s197 here; s400 on support later. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name LX_s96 $H --seed 96 > logs/LX_s96.log 2>&1 &
sleep 120; python train.py --name LX_s197 $H --seed 197 > logs/LX_s197.log 2>&1 &
wait; echo LXM_DONE
