#!/bin/bash
# GRU component knock-outs inside the minGRU block (teacher8, 14 ep, d192 L2); compare with AB_grublock2 (full GRU) and MG8 (minGRU). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T8="--maskw data/train_pm.npy --teacher data/train_tch8.npy --kd 30 --dist 1.0 --lr 0.001 --bs 16 --chunk 1000 --epochs 14 --layers 2 --hid 192"
sleep 1500
waitfree 10000; python train.py --name KO_noreset $T8 --cell mingru-H192-g1-r0 --seed 111 > logs/KO_noreset.log 2>&1 & sleep 600
waitfree 10000; python train.py --name KO_inputgates $T8 --cell mingru-H192-g1-i1 --seed 112 > logs/KO_inputgates.log 2>&1 & sleep 600
waitfree 10000; python train.py --name KO_allinput $T8 --cell mingru-H192-g1-i1-n0 --seed 113 > logs/KO_allinput.log 2>&1 &
wait
python eval_mix.py AB_grublock2 KO_noreset KO_inputgates KO_allinput AB_gruplain MG8_d192L2_e14 MG8_d192L2_e14s2 AB_mgnomlp > logs/ko_eval.log 2>&1; echo KO_DONE
