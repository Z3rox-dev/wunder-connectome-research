#!/bin/bash
# B-side student FAMILY MIX (support-3, local, teacher LTLL): third seeds STLTL_s300 (minGRU) + STLTLR_s300 (LRU), then ensembles of 3:
# 3 minGRU / 2 minGRU + 1 LRU / 1 minGRU + 2 LRU / 3 LRU (r3 and quiet bucket). Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SK="--addvalid v1 --vrep 3 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchLTLL.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --evals 4 --graph 1 --sx 256,2048"
python train.py --name STLTL_s300 $SK --cell mingru-H192 --compile 1 --seed 300 > logs/STLTL_s300.log 2>&1 &
sleep 60
python train.py --name STLTLR_s300 $SK --cell lru-N96 --compile 0 --seed 300 > logs/STLTLR_s300.log 2>&1 &
wait
python eval_mix.py STLTL_s96 STLTL_s197 STLTL_s300 STLTLR_s96 STLTLR_s197 STLTLR_s300 > logs/bmix_eval.log 2>&1
{ python plots/v2ens.py STLTL_s96+STLTL_s197+STLTL_s300 STLTL_s96+STLTL_s197+STLTLR_s96 STLTL_s96+STLTLR_s96+STLTLR_s197 STLTLR_s96+STLTLR_s197+STLTLR_s300 STLTL_s300+STLTLR_s300; python plots/v2abs.py STLTL_s300 STLTLR_s300; } > logs/bmix.log 2>&1
echo BMIX_DONE >> logs/queue_lab.out
