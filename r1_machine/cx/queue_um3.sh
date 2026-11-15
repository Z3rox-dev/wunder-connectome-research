#!/bin/bash
# Unmix incl. i0 price blocks (--unmix 3), paired seed 96 with UM_s96, teacher9. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python train.py --name UM3_s96 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch9.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 3 --seed 96 > logs/UM3_s96.log 2>&1
python eval_mix.py UM3_s96 UM_s96 > logs/um3_eval.log 2>&1; python paired_boot.py UM_s96 UM3_s96 > logs/um3_boot.log 2>&1; echo UM3_DONE
