#!/bin/bash
# Third paired comparison teacher11 vs teacher10 students (seed 300), unmix, train only. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --seed 300"
python train.py --name UT10_s300 $B --teacher data/train_tch10.npy > logs/UT10_s300.log 2>&1 &
sleep 120; python train.py --name UT11_s300 $B --teacher data/train_tch11.npy > logs/UT11_s300.log 2>&1 &
wait
python eval_mix.py UT11_s300 UT10_s300 > logs/t11c_eval.log 2>&1; python paired_boot.py UT10_s300 UT11_s300 > logs/t11c_boot.log 2>&1; echo T11C_DONE
