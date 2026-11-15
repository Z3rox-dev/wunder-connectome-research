#!/bin/bash
# Ablation GRU vs minGRU: same teacher8 / 14 ep / d192 L2. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T8="--maskw data/train_pm.npy --teacher data/train_tch8.npy --kd 30 --dist 1.0 --lr 0.001 --bs 16 --chunk 1000 --epochs 14 --layers 2 --hid 192"
waitfree 7000; python train.py --name AB_grublock $T8 --cell mingru-H192-g1 --seed 101 > logs/AB_grublock.log 2>&1 & sleep 400
waitfree 7000; python train.py --name AB_mgnomlp $T8 --cell mingru-H192-m0 --seed 102 > logs/AB_mgnomlp.log 2>&1 & sleep 400
waitfree 7000; python train.py --name AB_gruplain $T8 --cell gru --seed 103 > logs/AB_gruplain.log 2>&1 &
wait
python eval_mix.py AB_grublock AB_mgnomlp AB_gruplain MG8_d192L2_e14 MG8_d192L2_e14s2 > logs/abl_eval.log 2>&1; echo ABL_DONE
