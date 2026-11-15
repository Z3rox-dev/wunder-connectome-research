#!/bin/bash
# Main box: after the main BV3G students finish, per-regime KD proxy follow-ups: VAkr_s197 (--kdreg .5,.5,.5,2 replica) and VAkr1_s96 (--kdreg 1,1,1,2). Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "DONE best" logs/BV3G_T12H_s96.log 2>/dev/null && grep -q "DONE best" logs/BV3G_T12H_s197.log 2>/dev/null; do sleep 60; done
H="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name VAkr_s197 $H --kdreg 0.5,0.5,0.5,2 --seed 197 > logs/VAkr_s197.log 2>&1 &
sleep 120; python train.py --name VAkr1_s96 $H --kdreg 1,1,1,2 --seed 96 > logs/VAkr1_s96.log 2>&1 &
wait
python eval_mix.py VAkr_s197 VAkr1_s96 > logs/kr2_eval.log 2>&1
python paired_boot.py VA_s197 VAkr_s197 > logs/kr2_boot1.log 2>&1; python paired_boot.py VA_s96 VAkr1_s96 > logs/kr2_boot2.log 2>&1
python plots/regime_v2.py VA_s197 VAkr_s197 > logs/kr2_regime.log 2>&1; python plots/regime_v2.py VA_s96 VAkr1_s96 >> logs/kr2_regime.log 2>&1; echo KR2_DONE
