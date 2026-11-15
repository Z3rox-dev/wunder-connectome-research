#!/bin/bash
# Main box: SSIDE_s300 (side-shared encoder E=64, 3rd seed, pair UT10_s300) + SS48_s96 (cheaper E=48, pair UT10_s96/SSIDE_s96). Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1"
python train.py --name SSIDE_s300 $B --seed 300 --sside 64 > logs/SSIDE_s300.log 2>&1 &
sleep 120; python train.py --name SS48_s96 $B --seed 96 --sside 48 > logs/SS48_s96.log 2>&1 &
wait
python eval_mix.py SSIDE_s300 SS48_s96 SSIDE_s96 UT10_s300 UT10_s96 > logs/ss2_eval.log 2>&1
python paired_boot.py UT10_s300 SSIDE_s300 > logs/ss2_boot1.log 2>&1; python paired_boot.py UT10_s96 SS48_s96 SSIDE_s96 > logs/ss2_boot2.log 2>&1; echo SS2_DONE
