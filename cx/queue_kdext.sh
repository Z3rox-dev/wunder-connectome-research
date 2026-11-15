#!/bin/bash
# Imitation weight > 1: KD target = T + lambda (T - y), lambda 0.2 / 0.5, unmix recipe paired with UM_s96 (seed 96). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch9.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --seed 96"
waitfree 7000; python train.py --name KX02_s96 $B --kdext 0.2 > logs/KX02_s96.log 2>&1 & sleep 300
waitfree 7000; python train.py --name KX05_s96 $B --kdext 0.5 > logs/KX05_s96.log 2>&1 &
wait
python eval_mix.py KX02_s96 KX05_s96 UM_s96 > logs/kdext_eval.log 2>&1; python paired_boot.py UM_s96 KX02_s96 KX05_s96 > logs/kdext_boot.log 2>&1; echo KDEXT_DONE
