#!/bin/bash
# remote pruning arm: NAME SUBSET_OR_SEQW_FLAGS  (LE8F recipe + V1x3, seeds 96/197 concurrent, V2 scored later on main)
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
N=$1; F=$2
L="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher ${TCH:-data/train_tch10.npy} --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq 0 --fast 1 --graph 1"
python train.py --name ${N}_s96 $L $F --seed 96 > logs/${N}_s96.log 2>&1 & sleep 60
python train.py --name ${N}_s197 $L $F --seed 197 > logs/${N}_s197.log 2>&1 & wait
echo PR_DONE_$N >> logs/queue_lab.out
