#!/bin/bash
# Teacher-constraint ablation (paired: same seed/init/data order): KD 30 constant vs KD 30 annealed to 0 vs labels only. minGRU A13 recipe, teacher8, 14 ep. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --seed 171 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --dist 1.0 --lr 0.001 --gdiag 2000"
waitfree 7000; python train.py --name KDA_kd30 $B --teacher data/train_tch8.npy --kd 30 > logs/KDA_kd30.log 2>&1 & sleep 300
waitfree 7000; python train.py --name KDA_anneal $B --teacher data/train_tch8.npy --kd 30 --kdanneal 1 > logs/KDA_anneal.log 2>&1 & sleep 300
waitfree 7000; python train.py --name KDA_kd0 $B > logs/KDA_kd0.log 2>&1 &
wait
python eval_mix.py KDA_kd30 KDA_anneal KDA_kd0 > logs/kda_eval.log 2>&1; echo KDA_DONE
