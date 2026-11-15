#!/bin/bash
# Main box (next site probe of the recency series, built ahead): BV10 = T12H on train + valid x10 in the sampling pool (valid ~65% of samples), seeds 96/197 here, 400 on support. Same steps as BV3. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H="--addvalid all --vrep 10 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name BV10_T12H_s96 $H --seed 96 > logs/BV10_T12H_s96.log 2>&1 &
sleep 120; python train.py --name BV10_T12H_s197 $H --seed 197 > logs/BV10_T12H_s197.log 2>&1 &
wait; echo BV10M_DONE
