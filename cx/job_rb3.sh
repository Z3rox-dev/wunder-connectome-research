#!/bin/bash
# RB vs control, more PAIRED seeds (support-3): seed variance is large (LE8T s300/s400 V2 .6868/.6872 vs s500/s600 .6890/.6887; r3 sd ~.004).
# LE8T control and RBT05 (rba .5, train_rb5) at seeds 700/800, both with --fast 1 (same code path). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
[ -s data/train_rb5.npy ] || python rb_predict.py 5 5 RB5_f0 RB5_f1 > logs/rb_predict5.log 2>&1
./queue_lab.sh LE8TF 0 "--epochs 8 --vrep 0 --fast 1" 700 &
sleep 60
./queue_lab.sh RBT05F 0 "--epochs 8 --vrep 0 --rblab data/train_rb5.npy --rba 0.5 --fast 1" 700 &
wait
./queue_lab.sh LE8TF 0 "--epochs 8 --vrep 0 --fast 1" 800 &
sleep 60
./queue_lab.sh RBT05F 0 "--epochs 8 --vrep 0 --rblab data/train_rb5.npy --rba 0.5 --fast 1" 800 &
wait
echo RB3_DONE >> logs/queue_lab.out
