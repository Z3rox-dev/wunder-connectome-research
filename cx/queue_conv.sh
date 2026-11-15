#!/bin/bash
# Feng et al. block: causal depthwise conv (k=4) before each minGRU cell (spec -k4), unmix, teacher9, paired seeds 96/197. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192-k4 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch9.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1"
waitfree 7000; python train.py --name CV_k4_s96 $B --seed 96 > logs/CV_k4_s96.log 2>&1 & sleep 300
waitfree 7000; python train.py --name CV_k4_s197 $B --seed 197 > logs/CV_k4_s197.log 2>&1 &
wait
python eval_mix.py CV_k4_s96 CV_k4_s197 UM_s96 UM_s197 > logs/conv_eval.log 2>&1; python paired_boot.py UM_s96 CV_k4_s96 > logs/conv_boot1.log 2>&1; python paired_boot.py UM_s197 CV_k4_s197 > logs/conv_boot2.log 2>&1; echo CONV_DONE
