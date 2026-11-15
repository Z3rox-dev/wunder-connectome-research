#!/bin/bash
# Cross-fitted lookahead-1 label models (diagnostic-privileged, used only to build training targets). fold k left out of training. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --dist 1.0 --lr 0.001 --unmix 1 --look 5:0-112"
python train.py --name RB5_f0 $B --fold 0/2 --seed 401 > logs/RB5_f0.log 2>&1 &
sleep 120; python train.py --name RB5_f1 $B --fold 1/2 --seed 402 > logs/RB5_f1.log 2>&1 &
wait; echo RB5_DONE
