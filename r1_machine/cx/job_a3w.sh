#!/bin/bash
# A-side ensemble size at equal cost (support-2, local chain judge): third seeds STY160_s300 (width 160) and STE8Y_s300 (width 192), teacher E8RY ->
# compare 3 x 160 (cost ~2.25) vs 2 x 192 (2.0) vs 3 x 192. Waits for W128_DONE. Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q W128_DONE logs/queue_lab.out; do sleep 30; done
SK="--addvalid v1 --vrep 3 --layers 2 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchE8RY.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --graph 1"
python train.py --name STY160_s300 $SK --cell mingru-H160 --hid 160 --seed 300 > logs/STY160_s300.log 2>&1 &
sleep 60
python train.py --name STE8Y_s300 $SK --cell mingru-H192 --hid 192 --seed 300 > logs/STE8Y_s300.log 2>&1 &
wait
python eval_mix.py STY160_s300 STE8Y_s300 > logs/a3w_eval.log 2>&1
python plots/v2ens.py STE8Y_s96+STE8Y_s197 STY160_s96+STY160_s197+STY160_s300 STE8Y_s96+STE8Y_s197+STE8Y_s300 STY128_s96+STY128_s197+STY128_s300+STY128_s400 > logs/a3w.log 2>&1
echo A3W_DONE >> logs/queue_lab.out
