#!/bin/bash
# Main box: HIER_s300 + HIER_s400 (teacher10), pairs UT10_s300/UT10_s400 -> 4 seeds of the hierarchical encoder. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name HIER_s300 $B --seed 300 > logs/HIER_s300.log 2>&1 &
sleep 120; python train.py --name HIER_s400 $B --seed 400 > logs/HIER_s400.log 2>&1 &
wait
python eval_mix.py HIER_s300 HIER_s400 UT10_s300 UT10_s400 SENC_s300 SENC_s400 > logs/hier2_eval.log 2>&1
python paired_boot.py UT10_s300 HIER_s300 SENC_s300 > logs/hier2_boot1.log 2>&1; python paired_boot.py UT10_s400 HIER_s400 SENC_s400 > logs/hier2_boot2.log 2>&1; echo HIER2_DONE
