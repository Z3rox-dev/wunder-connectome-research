#!/bin/bash
# Main box: SS48_s197 + SS48_s300 (side-shared encoder E=48, cheaper than baseline in the kernel), pairs UT10_s197/UT10_s300 -> candidate members for a cost-safe U21. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48"
python train.py --name SS48_s197 $B --seed 197 > logs/SS48_s197.log 2>&1 &
sleep 120; python train.py --name SS48_s300 $B --seed 300 > logs/SS48_s300.log 2>&1 &
wait
python eval_mix.py SS48_s197 SS48_s300 UT10_s197 UT10_s300 > logs/ss48_eval.log 2>&1; python paired_boot.py UT10_s197 SS48_s197 > logs/ss48_boot1.log 2>&1; python paired_boot.py UT10_s300 SS48_s300 > logs/ss48_boot2.log 2>&1; echo SS48_DONE
