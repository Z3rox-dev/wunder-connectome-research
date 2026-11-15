#!/bin/bash
# Main box: large-tick sweep #1 moved here (support box 56305804 was stopped at 17:30 UTC, VAlxC4k_s96 lost at ~25%). Starts after VAlxO_s96 (OV_DONE) to keep <= 3 trainings.
# VAlxC4k_s96 = VAlx recipe with --chunk 4000 vs VAlx_s96. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q OV_DONE logs/queue_ov.out 2>/dev/null; do sleep 60; done
K="--addvalid v1 --vrep 3 --sx 256,2048 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 96"
python train.py --name VAlxC4k_s96 $K --chunk 4000 > logs/VAlxC4k_s96.log 2>&1
python eval_mix.py VAlxC4k_s96 > logs/bt1_eval.log 2>&1; python plots/regime4_v2.py VAlx_s96 VAlxC4k_s96 > logs/bt1_regime.log 2>&1
echo BT1_DONE > logs/queue_bt1.out
