#!/bin/bash
# Same per-row compute as A13 but deeper: minGRU 3x160 (teacher8, 14 ep). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
waitfree 7000; python train.py --name MG8_d160L3 --cell mingru-H160 --layers 3 --hid 160 --seed 151 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch8.npy --kd 30 --dist 1.0 --lr 0.001 > logs/MG8_d160L3.log 2>&1
python eval_mix.py MG8_d160L3 MG8_d192L2_e14 MG8_d192L2_e14s2 > logs/deep_eval.log 2>&1; echo DEEP_DONE
