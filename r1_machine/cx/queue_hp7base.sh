#!/bin/bash
# HP07 NORMAL-training baselines at seeds 400/500 (fair reference for the HP07 + random-window seed check HPW1k/HPW2k s400/s500).
# Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --unmix 1 --sside 48 --lr 0.001 --kd 20 --kdreg 0.5,0.5,0.5,3 --sx 128,1024 --wd 0.03 --hier 96 --dist 1.0 --mse 0.05"
python train.py --name HP07_s400 $H --seed 400 > logs/HP07_s400.log 2>&1 &
sleep 90; python train.py --name HP07_s500 $H --seed 500 > logs/HP07_s500.log 2>&1 &
wait
python eval_mix.py HP07_s400 HP07_s500 > logs/hp7base_eval.log 2>&1; echo HP7BASE_DONE > logs/queue_hp7base.out
