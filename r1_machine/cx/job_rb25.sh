#!/bin/bash
# RB-AT-LABEL-LEVEL, longer lookahead (support-3): current label recipe + --look 25 (all columns 25 rows ahead), cross-fitted in 2 folds of
# train (RB25_f0/f1) -> data/train_rb25.npy -> train-only label member RBT25_s300 (rba 1; pair LE8T_s300 V2 .6868). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
K="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --hier 128 --dist 1.0 --compile 1 --evals 2"
for f in 0 1; do python train.py --name RB25_f$f $K --look 25:0-112 --fold $f/2 --seed 9$f > logs/RB25_f$f.log 2>&1 & sleep 90; done
wait
python rb_predict.py 25 25 RB25_f0 RB25_f1 > logs/rb_predict25.log 2>&1
grep -q DONE logs/rb_predict25.log || { echo RB25_FAIL >> logs/queue_lab.out; exit 1; }
./queue_lab.sh RBT25 0 "--epochs 8 --vrep 0 --rblab data/train_rb25.npy --rba 1" 300
echo RB25_DONE >> logs/queue_lab.out
