#!/bin/bash
# Retry the two OOM-killed runs, one at a time. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
waitfree 12000; python train.py --name MG8_d192L2_e14_full --addvalid all --cell mingru-H192 --layers 2 --hid 192 --seed 97 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch8.npy --kd 30 --dist 1.0 --lr 0.001 > logs/MG8_d192L2_e14_full.log 2>&1 &
sleep 600; waitfree 12000; python train.py --name AB_grublock2 --maskw data/train_pm.npy --teacher data/train_tch8.npy --kd 30 --dist 1.0 --lr 0.001 --bs 16 --chunk 1000 --epochs 14 --layers 2 --hid 192 --cell mingru-H192-g1 --seed 101 > logs/AB_grublock2.log 2>&1 &
wait
python export_mingru_onnx.py runs/MG8_d192L2_e14_full_last.pt sub/B13_mingru192t8_full > logs/B13_export.log 2>&1 && cp sub/B13_mingru192t8_full.zip /workspace/submission_B13_mingru_t8_train_plus_valid.zip; echo RETRY_DONE
