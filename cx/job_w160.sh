#!/bin/bash
# WIDTH test (support-2, local chain judge): kr students of teacher E8RY at width 160 (mingru-H160, hid 160; ~75% of the C-kernel cost of 192)
# vs STE8Y (width 192, pair .6927). Motivation: 4 B students of width 160 ~ cost of RT32's 3 x 192 -> more B diversity at equal site time.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SK="--addvalid v1 --vrep 3 --cell mingru-H160 --layers 2 --hid 160 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchE8RY.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --graph 1"
python train.py --name STY160_s96 $SK --seed 96 > logs/STY160_s96.log 2>&1 &
sleep 60
python train.py --name STY160_s197 $SK --seed 197 > logs/STY160_s197.log 2>&1 &
wait
python eval_mix.py STY160_s96 STY160_s197 > logs/w160_eval.log 2>&1
{ python plots/v2abs.py STY160_s96 STY160_s197 STE8Y_s96 STE8Y_s197; python plots/v2ens.py STY160_s96+STY160_s197 STE8Y_s96+STE8Y_s197; } > logs/w160.log 2>&1
echo W160_DONE >> logs/queue_lab.out
