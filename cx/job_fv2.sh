#!/bin/bash
# FAST-TRAINING step 2 (main): larger batch with square-root LR scaling for Adam (Malladi et al. 2022): bs 32, lr 1.4e-3, LE8T recipe s300,
# chunk 1000 (FV3) and chunk 2000 (FV4) vs LE8T_s300 (V2 .6868) / FV1 / FV2. Waits for job_fv.sh. Never stops machines; never submits.
cd /workspace/cx
until grep -q FV_DONE logs/queue_lab.out; do sleep 30; done
./queue_lab.sh FV3 0 "--epochs 8 --vrep 0 --fast 1 --bs 32 --lr 0.0014 --teacher data/train_tch10.npy" 300 &
sleep 60
./queue_lab.sh FV4 0 "--epochs 8 --vrep 0 --fast 1 --bs 32 --lr 0.0014 --chunk 2000 --teacher data/train_tch10.npy" 300 &
wait
echo FV2_DONE >> logs/queue_lab.out
