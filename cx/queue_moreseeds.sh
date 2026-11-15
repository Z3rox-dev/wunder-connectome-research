#!/bin/bash
# Two more teacher10 unmix students (seeds 400/500) for a larger C-kernel ensemble pool. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1"
python train.py --name UT10_s400 $B --seed 400 > logs/UT10_s400.log 2>&1 &
sleep 120; python train.py --name UT10_s500 $B --seed 500 > logs/UT10_s500.log 2>&1 &
wait
python eval_mix.py UT10_s400 UT10_s500 > logs/moreseeds_eval.log 2>&1; echo MORESEEDS_DONE
