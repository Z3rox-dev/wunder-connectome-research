#!/bin/bash
# teacher11 (MG11u_d256L3 + G11u_tcn256 + UT10_s96 + UT10_s197, valid .6931) and two unmix students (train only, seeds 96/197). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python teacher.py 11 MG11u_d256L3 G11u_tcn256 UT10_s96 UT10_s197 > logs/teacher11.log 2>&1
grep -q DONE logs/teacher11.log || { echo TEACHER11_FAILED; exit 1; }
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch11.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1"
python train.py --name UT11_s96 $B --seed 96 > logs/UT11_s96.log 2>&1 &
sleep 300; python train.py --name UT11_s197 $B --seed 197 > logs/UT11_s197.log 2>&1 &
wait
python eval_mix.py UT11_s96 UT11_s197 UT10_s96 UT10_s197 > logs/t11_eval.log 2>&1
python paired_boot.py UT10_s96 UT11_s96 > logs/t11_boot1.log 2>&1; python paired_boot.py UT10_s197 UT11_s197 > logs/t11_boot2.log 2>&1; echo T11_DONE
