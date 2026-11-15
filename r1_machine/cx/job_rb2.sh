#!/bin/bash
# RB label-level replication (support-2): best variants RBT05 (rba .5) and RBT1D3 (rba 1, dist .3), seeds 500/600 (pairs LE8T_s500/s600 on s3)
# -> also 4-member RB ensembles (s300-600) for the teacher-level test vs the LE8T s300-600 ensemble. Never stops machines; never submits.
cd /workspace/cx
./queue_lab.sh RBT05 0 "--epochs 8 --vrep 0 --rblab data/train_rb5.npy --rba 0.5" 500 &
sleep 90
./queue_lab.sh RBT1D3 0 "--epochs 8 --vrep 0 --rblab data/train_rb5.npy --rba 1 --dist 0.3" 500 &
wait
./queue_lab.sh RBT05 0 "--epochs 8 --vrep 0 --rblab data/train_rb5.npy --rba 0.5" 600 &
sleep 90
./queue_lab.sh RBT1D3 0 "--epochs 8 --vrep 0 --rblab data/train_rb5.npy --rba 1 --dist 0.3" 600 &
wait
echo RB2_DONE >> logs/queue_lab.out
