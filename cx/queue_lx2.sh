#!/bin/bash
# Main box: 4th large-tick-set model LX_s300 (same recipe as queue_lx.sh) after LX_s96/s197 -> large set of 4 (large tick gains up to 4 members; small ticks saturate at 2). Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q LXM_DONE logs/queue_lx.out 2>/dev/null; do sleep 60; done
python train.py --name LX_s300 --subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 300 > logs/LX_s300.log 2>&1
echo LX2_DONE
