#!/bin/bash
# Learning curve of the A13 recipe at EQUAL optimisation steps: 1/2 and 1/4 of the fit sequences (teacher8 fixed). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher data/train_tch8.npy --kd 30 --dist 1.0 --lr 0.001"
waitfree 7000; python train.py --name LC_half $B --nseq 5103 --epochs 28 --seed 181 > logs/LC_half.log 2>&1 & sleep 300
waitfree 7000; python train.py --name LC_quarter $B --nseq 2551 --epochs 56 --seed 182 > logs/LC_quarter.log 2>&1 &
wait
python eval_mix.py LC_quarter LC_half MG8_d192L2_e14 MG8_d192L2_e14s2 MG8_d192L2_e14s3 > logs/lc_eval.log 2>&1; echo LC_DONE
