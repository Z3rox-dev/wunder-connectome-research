#!/bin/bash
# Support box: third seed of the best-queue imbalance experiment (--qimb 1), U18 recipe. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --qimb 1"
python train.py --name QI_s300 $B --seed 300 > logs/QI_s300.log 2>&1
echo QIMB3_DONE
