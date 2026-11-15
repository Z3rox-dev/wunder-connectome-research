#!/bin/bash
# B14 = A14 recipe (minGRU chrono c1000, teacher9, 14 ep) on train+valid. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
waitfree 7000; python train.py --name MG9c_d192L2_e14_full --addvalid all --cell mingru-H192-c1000 --layers 2 --hid 192 --seed 99 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch9.npy --kd 30 --dist 1.0 --lr 0.001 > logs/MG9c_d192L2_e14_full.log 2>&1
python export_mingru_onnx.py runs/MG9c_d192L2_e14_full_last.pt sub/B14_mingru192c_full > logs/B14_export.log 2>&1 && cp sub/B14_mingru192c_full.zip /workspace/submission_B14_mingru_chrono_t9_train_plus_valid.zip; echo B14_DONE
