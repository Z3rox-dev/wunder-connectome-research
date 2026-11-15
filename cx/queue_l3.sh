#!/bin/bash
# Equal-deploy-cost comparison: minGRU 3x192 student (teacher10, unmix) seeds 96 and 197 vs the 2-layer students. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 3 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1"
python train.py --name UT10L3_s96 $B --seed 96 > logs/UT10L3_s96.log 2>&1 &
sleep 120; python train.py --name UT10L3_s197 $B --seed 197 > logs/UT10L3_s197.log 2>&1 &
wait
python eval_mix.py UT10L3_s96 UT10L3_s197 UT10_s96 UT10_s197 > logs/l3_eval.log 2>&1; python paired_boot.py UT10_s96 UT10L3_s96 > logs/l3_boot1.log 2>&1; python paired_boot.py UT10_s197 UT10L3_s197 > logs/l3_boot2.log 2>&1; echo L3_DONE
