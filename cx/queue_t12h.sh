#!/bin/bash
# Support after T12B: T12H_s96 + T12H_s197 = hierarchical-encoder students of teacher12 (combines the two best results). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q T12B_DONE logs/queue_t12b.out 2>/dev/null; do sleep 120; done
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name T12H_s96 $B --seed 96 > logs/T12H_s96.log 2>&1 &
sleep 120; python train.py --name T12H_s197 $B --seed 197 > logs/T12H_s197.log 2>&1 &
wait; echo T12H_DONE
