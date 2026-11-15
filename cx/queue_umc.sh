#!/bin/bash
# Unmix + chrono (A14 recipe + --unmix 1), teacher9, 2 seeds paired with UM_s96 / UM_s197. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192-c1000 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch9.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1"
waitfree 7000; python train.py --name UMc_s96 $B --seed 96 > logs/UMc_s96.log 2>&1 & sleep 300
waitfree 7000; python train.py --name UMc_s197 $B --seed 197 > logs/UMc_s197.log 2>&1 &
wait
python eval_mix.py UMc_s96 UMc_s197 UM_s96 UM_s197 MG9c_d192L2_e14 > logs/umc_eval.log 2>&1; echo UMC_DONE
