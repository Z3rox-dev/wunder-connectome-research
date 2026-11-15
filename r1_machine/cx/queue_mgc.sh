#!/bin/bash
# minGRU with log-uniform chrono gate init (spec -c1000), teacher9, 14 ep; compare with MG9_d192L2_e14. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
sleep 600; waitfree 7000; python train.py --name MG9c_d192L2_e14 --cell mingru-H192-c1000 --layers 2 --hid 192 --seed 98 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch9.npy --kd 30 --dist 1.0 --lr 0.001 > logs/MG9c_d192L2_e14.log 2>&1; echo MGC_DONE
