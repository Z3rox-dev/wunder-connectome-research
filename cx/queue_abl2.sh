#!/bin/bash
# GRU 1x256 (A4 size, cheap numpy deploy) with and without chrono init, teacher8, 14 ep. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T8="--maskw data/train_pm.npy --teacher data/train_tch8.npy --kd 30 --dist 1.0 --lr 0.001 --bs 16 --chunk 1000 --epochs 14 --cell gru --layers 1 --hid 256"
sleep 900
waitfree 7000; python train.py --name AB_gru256chrono $T8 --chrono 1000 --seed 104 > logs/AB_gru256chrono.log 2>&1 & sleep 400
waitfree 7000; python train.py --name AB_gru256 $T8 --seed 105 > logs/AB_gru256.log 2>&1 &
wait
python eval_mix.py AB_gru256chrono AB_gru256 > logs/abl2_eval.log 2>&1; echo ABL2_DONE
