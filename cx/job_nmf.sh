#!/bin/bash
# PRODUCTION variant: train + V1x3 (LE8F recipe) with uniform weights; judge V2 vs LE8F same seeds.
# HIDDEN TEST MASK question: what does mask weighting cost on UNSCORED-type moments? Train-only LE8T recipe with uniform row weights
# (no --maskw) vs LE8T (predicted-mask weights, floor .1), same seeds; judged later on ALL valid on scored / unscored / all rows.
# Usage: job_nm.sh SEED_A SEED_B
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
L="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --teacher ${TCH:-data/train_tch10.npy} --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq 0 --fast 1 --graph 1"
for s in $1 $2; do python train.py --name LE8FNM_s$s $L --seed $s > logs/LE8FNM_s$s.log 2>&1 & sleep 60; done; wait
for s in $1 $2; do [ -f runs/LE8FNM_s${s}_last.pt ] || { echo NMF_FAIL >> logs/queue_lab.out; exit 1; }; done
python eval_mix.py LE8FNM_s$1 LE8FNM_s$2 > /dev/null 2>&1
echo NMF_DONE >> logs/queue_lab.out
