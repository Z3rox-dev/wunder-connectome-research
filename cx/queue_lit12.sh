#!/bin/bash
# Main box: HIER_s96 + HIER_s197 (side encoder E1=48 -> shared instrument encoder E2=128), paired with UT10 / SENC / SS48 twins. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name HIER_s96 $B --seed 96 > logs/HIER_s96.log 2>&1 &
sleep 120; python train.py --name HIER_s197 $B --seed 197 > logs/HIER_s197.log 2>&1 &
wait
python eval_mix.py HIER_s96 HIER_s197 SENC_s96 SENC_s197 SS48_s96 SS48_s197 UT10_s96 UT10_s197 > logs/hier_eval.log 2>&1
python paired_boot.py UT10_s96 HIER_s96 SENC_s96 SS48_s96 > logs/hier_boot1.log 2>&1; python paired_boot.py UT10_s197 HIER_s197 SENC_s197 SS48_s197 > logs/hier_boot2.log 2>&1; echo HIER_DONE
