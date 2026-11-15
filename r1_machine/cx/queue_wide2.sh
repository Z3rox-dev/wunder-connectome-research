#!/bin/bash
# Re-run the OOM-killed wide-recurrence runs one at a time with a large memory margin. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--layers 2 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch9.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --seed 96"
waitfree 14000; python train.py --name WD_d96H384 $B --cell mingru-H384 --hid 96 > logs/WD_d96H384.log 2>&1 & sleep 600
waitfree 14000; python train.py --name WD_d128H512 $B --cell mingru-H512 --hid 128 > logs/WD_d128H512.log 2>&1 &
wait
python eval_mix.py WD_d96H384 WD_d128H512 WD_d128H512b UM_s96 > logs/wide_eval.log 2>&1; python paired_boot.py UM_s96 WD_d96H384 WD_d128H512 WD_d128H512b > logs/wide_boot.log 2>&1; echo WIDE2_DONE
