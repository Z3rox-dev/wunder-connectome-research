#!/bin/bash
# After RB1_f0/f1: cross-fitted lookahead-1 targets -> students with Rao-Blackwellised label losses (rba 1.0 and 0.5), U18 recipe, seed 96. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q RB5_DONE logs/queue_rb5a.out 2>/dev/null; do sleep 60; done
python rb_predict.py 5 5 RB5_f0 RB5_f1 > logs/rb5_predict.log 2>&1
grep -q DONE logs/rb5_predict.log || { echo RBPRED_FAILED; exit 1; }
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --seed 96 --rblab data/train_rb5.npy"
python train.py --name RBL5a1_s96 $B --rba 1.0 > logs/RBL5a1_s96.log 2>&1 &
sleep 120; python train.py --name RBL5a05_s96 $B --rba 0.5 > logs/RBL5a05_s96.log 2>&1 &
wait
python eval_mix.py RBL5a1_s96 RBL5a05_s96 UT10_s96 > logs/rbl5_eval.log 2>&1; python paired_boot.py UT10_s96 RBL5a1_s96 RBL5a05_s96 > logs/rbl5_boot.log 2>&1; echo RBL5_DONE
