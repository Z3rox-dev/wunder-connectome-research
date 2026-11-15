#!/bin/bash
# DATA PRUNING arm 3 (literature: down-weight rather than drop): bottom-decile predictability sequences weighted 0.5 (--seqw), LE8F recipe s96/s197, V2.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
until grep -qx PRUNE_DONE logs/queue_lab.out; do sleep 60; done
L="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq 0 --fast 1 --graph 1 --seqw data/train_seqw_soft10.npy"
python train.py --name LE8SW_s96 $L --seed 96 > logs/LE8SW_s96.log 2>&1 & sleep 60
python train.py --name LE8SW_s197 $L --seed 197 > logs/LE8SW_s197.log 2>&1 & wait
python eval_mix.py LE8SW_s96 LE8SW_s197 > /dev/null 2>&1
{ python plots/v2abs.py LE8SW_s96 LE8SW_s197 LE8F_s96 LE8F_s197; python plots/r3_cluster.py LE8SW_s96 LE8SW_s197 LE8F_s96 LE8F_s197; } > logs/prune2.log 2>&1
echo PRUNE2_DONE >> logs/queue_lab.out
