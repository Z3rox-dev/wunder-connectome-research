#!/bin/bash
# Other positive minGRU candidates: softplus and exp (log-space scan), teacher8, 14 ep. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T8="--maskw data/train_pm.npy --teacher data/train_tch8.npy --kd 30 --dist 1.0 --lr 0.001 --bs 16 --chunk 1000 --epochs 14 --layers 2 --hid 192"
waitfree 7000; python train.py --name ACT_softplus $T8 --cell mingru-H192-a3 --seed 123 > logs/ACT_softplus.log 2>&1 & sleep 300
waitfree 7000; python train.py --name ACT_exp $T8 --cell mingru-H192-a4 --seed 124 > logs/ACT_exp.log 2>&1 &
wait
python eval_mix.py ACT_softplus ACT_exp ACT_linear ACT_tanh MG8_d192L2_e14 MG8_d192L2_e14s2 > logs/act2_eval.log 2>&1; echo ACT2_DONE
