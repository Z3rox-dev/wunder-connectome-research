#!/bin/bash
# production LRU B student #2 (support-3): QLR_s197 = lx recipe with lru-N96 d192 L2, teacher LTL (copied from main), all valid, graph compile 0.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell lru-N96 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchLTL.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 0 --evals 2 --graph 1"
python train.py --name QLR_s197 $B --seed 197 > logs/QLR_s197.log 2>&1
[ -s runs/QLR_s197_last.pt ] && echo QLR2_DONE >> logs/queue_lab.out || echo QLR2_FAIL >> logs/queue_lab.out
