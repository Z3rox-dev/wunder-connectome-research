#!/bin/bash
# QDW: label members (LE8F recipe, 100% train + V1x3, 8 ep, graph) with large-tick rows deep in quiet intervals down-weighted (--qdw 50); vs LE8F same seeds.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
L="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq 0 --graph 1 --qdw 50"
python train.py --name LE8Q_s300 $L --seed 300 > logs/LE8Q_s300.log 2>&1 & sleep 60
python train.py --name LE8Q_s400 $L --seed 400 > logs/LE8Q_s400.log 2>&1 & wait
python eval_mix.py LE8Q_s300 LE8Q_s400 LE8F_s300 LE8F_s400 > /dev/null 2>&1
{ python plots/v2abs.py LE8Q_s300 LE8Q_s400 LE8F_s300 LE8F_s400; python plots/r3_cluster.py LE8Q_s300 LE8Q_s400 LE8F_s300 LE8F_s400; } > logs/qdw2.log 2>&1
echo QDW2_DONE >> logs/queue_lab.out
