#!/bin/bash
# Narrow residual stream + wide recurrence (Patrick Yam JS2024 style): minGRU d96/H384 and d128/H512, plus AdamW betas (0.95, 0.9999). unmix, teacher9, seed 96. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--layers 2 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch9.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --seed 96"
waitfree 7000; python train.py --name WD_d96H384 $B --cell mingru-H384 --hid 96 > logs/WD_d96H384.log 2>&1 & sleep 300
waitfree 7000; python train.py --name WD_d128H512 $B --cell mingru-H512 --hid 128 > logs/WD_d128H512.log 2>&1 & sleep 300
waitfree 7000; python train.py --name WD_d128H512b $B --cell mingru-H512 --hid 128 --b1 0.95 --b2 0.9999 > logs/WD_d128H512b.log 2>&1 &
wait
python eval_mix.py WD_d96H384 WD_d128H512 WD_d128H512b UM_s96 > logs/wide_eval.log 2>&1; python paired_boot.py UM_s96 WD_d96H384 WD_d128H512 WD_d128H512b > logs/wide_boot.log 2>&1; echo WIDE_DONE
