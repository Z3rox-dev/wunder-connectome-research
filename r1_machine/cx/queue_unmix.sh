#!/bin/bash
# Unmixed volume inputs (--unmix 1) for the minGRU, paired with same-seed controls. teacher9, 14 ep. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch9.npy --kd 30 --dist 1.0 --lr 0.001"
waitfree 7000; python train.py --name UM_s96 $B --unmix 1 --seed 96 > logs/UM_s96.log 2>&1 & sleep 300
waitfree 7000; python train.py --name UM_s197 $B --unmix 1 --seed 197 > logs/UM_s197.log 2>&1 & sleep 300
waitfree 7000; python train.py --name UC_s197 $B --seed 197 > logs/UC_s197.log 2>&1 &
wait
python eval_mix.py UM_s96 MG9_d192L2_e14 UM_s197 UC_s197 > logs/unmix_eval.log 2>&1
python paired_boot.py MG9_d192L2_e14 UM_s96 > logs/unmix_boot1.log 2>&1; python paired_boot.py UC_s197 UM_s197 > logs/unmix_boot2.log 2>&1; echo UNMIX_DONE
