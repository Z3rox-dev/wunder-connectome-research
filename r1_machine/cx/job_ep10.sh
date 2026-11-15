#!/bin/bash
# A-side student epochs (support-3, local chain): kr students of E8RY at 10 epochs (STE8Y10 s96/s197) vs 14 (STE8Y pair .6927). Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SK="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 10 --maskw data/train_pm.npy --teacher data/train_tchE8RY.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --graph 1"
python train.py --name STE8Y10_s96 $SK --seed 96 > logs/STE8Y10_s96.log 2>&1 &
sleep 60
python train.py --name STE8Y10_s197 $SK --seed 197 > logs/STE8Y10_s197.log 2>&1 &
wait
python eval_mix.py STE8Y10_s96 STE8Y10_s197 > logs/ep10_eval.log 2>&1
{ python plots/v2abs.py STE8Y10_s96 STE8Y10_s197 STE8Y_s96 STE8Y_s197; python plots/v2ens.py STE8Y10_s96+STE8Y10_s197 STE8Y_s96+STE8Y_s197; } > logs/ep10.log 2>&1
echo EP10_DONE >> logs/queue_lab.out
