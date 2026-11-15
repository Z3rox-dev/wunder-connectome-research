#!/bin/bash
# User-approved (2026-10-18): does valid-period data deserve more weight? train + V1 (x1, x3 oversampled), same steps, U18 recipe, seed 96; evaluate on V2 / holdout with *_last checkpoints vs UT10_s96 (train only). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --seed 96 --addvalid v1"
python train.py --name AV1x1_s96 $B --vrep 1 > logs/AV1x1_s96.log 2>&1 &
sleep 120; python train.py --name AV1x3_s96 $B --vrep 3 > logs/AV1x3_s96.log 2>&1 &
wait
python eval_mix.py AV1x1_s96_last AV1x3_s96_last UT10_s96_last > logs/vrep_eval.log 2>&1; python paired_boot.py UT10_s96_last AV1x1_s96_last AV1x3_s96_last > logs/vrep_boot.log 2>&1; echo VREP_DONE
