#!/bin/bash
# Site-search batch 2 (3rd GPU slot, seeds run one after another): RT2's LX recipe with ONE change (--kdreg 0.5,0.5,0.5,3), seeds 96/197/300/400. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --kdreg 0.5,0.5,0.5,3"
for s in 96 197 300 400; do python train.py --name LXK3_s$s $B --seed $s > logs/LXK3_s$s.log 2>&1; done
echo LXK3_DONE >> logs/queue_site.out
