#!/bin/bash
# Seed-197 replica of one top random-search config (line $1 of hp_b2.txt) vs VAlx_s197 on V2 large tick. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
line=$(sed -n "$1p" hp_b2.txt); n=${line%%|*}; args=${line#*|}
python train.py --name ${n}_s197 --addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher $2 --unmix 1 --sside 48 --seed 197 $args > logs/${n}_s197.log 2>&1
python eval_mix.py ${n}_s197 > logs/hp2_eval_$n.log 2>&1; python plots/regime4_v2.py VAlx_s197 ${n}_s197 > logs/hp2_regime_$n.log 2>&1
echo HP2_DONE > logs/queue_hp2_$n.out
