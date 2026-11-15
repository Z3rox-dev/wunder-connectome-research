#!/bin/bash
# Sparse-unmixed trade blocks added to the volume unmix (--unmix 5), U18 recipe (teacher10), seed 96 paired with UT10_s96. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python train.py --name UM5_s96 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 5 --seed 96 > logs/UM5_s96.log 2>&1
python eval_mix.py UM5_s96 UT10_s96 > logs/um5_eval.log 2>&1; python paired_boot.py UT10_s96 UM5_s96 > logs/um5_boot.log 2>&1; echo UM5_DONE
