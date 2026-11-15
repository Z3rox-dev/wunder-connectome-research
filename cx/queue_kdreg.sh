#!/bin/bash
# A-SIDE KD weight on small ticks (main, local chain judge): kr students of E8RY with --kdreg 1,1,1,2 (KD 30 on small ticks) vs STE8Y (.5,.5,.5,2; pair .6927).
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
SK="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchE8RY.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 1,1,1,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --graph 1"
python train.py --name STKD1_s96 $SK --seed 96 > logs/STKD1_s96.log 2>&1 &
sleep 60
python train.py --name STKD1_s197 $SK --seed 197 > logs/STKD1_s197.log 2>&1 &
wait
python eval_mix.py STKD1_s96 STKD1_s197 STE8Y_s96 STE8Y_s197 > logs/kdreg_eval.log 2>&1
{ python plots/v2abs.py STKD1_s96 STKD1_s197 STE8Y_s96 STE8Y_s197; python plots/v2ens.py STKD1_s96+STKD1_s197 STE8Y_s96+STE8Y_s197; } > logs/kdreg.log 2>&1
echo KDREG_DONE >> logs/queue_lab.out
