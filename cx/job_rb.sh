#!/bin/bash
# RB-AT-LABEL-LEVEL test (support-2): cross-fitted lookahead-5 targets (RB5_f0/f1, 10-18) -> data/train_rb5.npy, then TRAIN-ONLY
# label members (LE8T recipe: kd 0, 8 ep, vrep 0) with Rao-Blackwellised targets, seed 300 paired with LE8T_s300 (V1 .6937 / V2 .6868).
# RBT1 = wcorr on RB (CE on raw y); RBT1D3 = same + raw-label CE weight .3; RBT05 = wcorr on .5 RB + .5 y. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -s data/train_rb5.npy ] || python rb_predict.py 5 5 RB5_f0 RB5_f1 > logs/rb_predict5.log 2>&1
grep -q DONE logs/rb_predict5.log || { echo RB_FAIL >> logs/queue_lab.out; exit 1; }
./queue_lab.sh RBT1 0 "--epochs 8 --vrep 0 --rblab data/train_rb5.npy --rba 1" 300 &
sleep 90
./queue_lab.sh RBT1D3 0 "--epochs 8 --vrep 0 --rblab data/train_rb5.npy --rba 1 --dist 0.3" 300 &
sleep 90
./queue_lab.sh RBT05 0 "--epochs 8 --vrep 0 --rblab data/train_rb5.npy --rba 0.5" 300 &
wait
echo RB_DONE >> logs/queue_lab.out
