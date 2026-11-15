#!/bin/bash
# Does training on TRUE scored-row masks beat predicted masks? Train on V1 only (true mask vs predicted valid_pm_fromv2), U18 recipe (teacher10 KD, unmix), 40 epochs over 936 seqs, evaluate on V2 / holdout (_last). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 40 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --seed 96"
python train.py --name VO_true_s96 $B --validonly true > logs/VO_true_s96.log 2>&1 &
sleep 120; python train.py --name VO_pred_s96 $B --validonly pred > logs/VO_pred_s96.log 2>&1 &
wait
python eval_mix.py VO_true_s96_last VO_pred_s96_last > logs/mask_eval.log 2>&1; python paired_boot.py VO_pred_s96_last VO_true_s96_last > logs/mask_boot.log 2>&1; echo MASK_DONE
