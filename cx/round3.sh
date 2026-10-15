#!/bin/bash
cd /workspace/cx; source /venv/main/bin/activate
python teacher.py 3 C1 C2 Q1 TD0 D1 Z5_tcn_s2 Y3_tcn W3 > logs/teacher3.log 2>&1
M="--maskw data/train_pm.npy --dist 1.0 --teacher data/train_tch3.npy --kd 30 --epochs 8 --layers 1 --hid 128 --seed 61"
python train.py --name Q5 $M > logs/Q5.log 2>&1 &
python train.py --name Q5_full --addvalid all $M > logs/Q5_full.log 2>&1 &
wait
python eval_mix.py Q1 Q5 > logs/round3_eval.log 2>&1
echo ROUND3_DONE >> logs/round3_eval.log
