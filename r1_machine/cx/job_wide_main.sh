#!/bin/bash
# Seed-197 replicas of the WIDE/DEEP early-stopped label members (pair with s3's s96): LE8W (H320 d320 x2), LE8D (H192 x3); LE8F recipe.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
L="--addvalid v1 --vrep 3 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq 0 --graph 1"
python train.py --name LE8W_s197 $L --cell mingru-H320 --hid 320 --layers 2 --seed 197 > logs/LE8W_s197.log 2>&1 & sleep 60
python train.py --name LE8D_s197 $L --cell mingru-H192 --hid 192 --layers 3 --seed 197 > logs/LE8D_s197.log 2>&1 & wait
python plots/v2abs.py LE8W_s197 LE8D_s197 > logs/wide_main.log 2>&1
echo WIDEM_DONE >> logs/queue_lab.out
