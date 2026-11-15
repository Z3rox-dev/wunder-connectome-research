#!/bin/bash
# PRODUCTION role-swap label members (speculative, ahead of the s2 seed confirmation): LE8A recipe (queue_prod1: --epochs 8 --addvalid all, tch10)
# + --swap 0.3, epochs 11 (originals seen ~8x), --graph 0 (graph does not support swap). For a B/A teacher with swap members. Marker ASW_DONE/ASW_FAIL.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
K="--addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 11 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq 0 --fast 1 --graph 0 --swap 0.3"
for s in "$@"; do python train.py --name LE8ASW_s$s $K --seed $s > logs/LE8ASW_s$s.log 2>&1 & sleep 60; done; wait
for s in "$@"; do [ -f runs/LE8ASW_s${s}_last.pt ] || { echo ASW_FAIL >> logs/queue_lab.out; exit 1; }; done
echo ASW_DONE >> logs/queue_lab.out
