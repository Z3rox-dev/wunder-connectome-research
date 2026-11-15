#!/bin/bash
# Main box: FORWARD test of long-memory context (unexplored corner: in-period null, never tested forward): VAsx_s96/s197 = VA recipe (train + V1 x3, teacher12, kd30, HIER) + --sx 256,2048 (x - EMA, EMA|dx| of the 112 raw columns -> 16-dim projection). Judge on V2 vs VA_s96/VA_s197. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "DONE best" logs/BV3K_s96.log 2>/dev/null && grep -q "DONE best" logs/BV3K_s197.log 2>/dev/null; do sleep 60; done
H="--addvalid v1 --vrep 3 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name VAsx_s96 $H --seed 96 > logs/VAsx_s96.log 2>&1 &
sleep 120; python train.py --name VAsx_s197 $H --seed 197 > logs/VAsx_s197.log 2>&1 &
wait
python eval_mix.py VAsx_s96 VAsx_s197 > logs/sx_eval.log 2>&1
python paired_boot.py VA_s96 VAsx_s96 > logs/sx_boot1.log 2>&1; python paired_boot.py VA_s197 VAsx_s197 > logs/sx_boot2.log 2>&1
python plots/regime_v2.py VA_s96 VAsx_s96 > logs/sx_regime.log 2>&1; python plots/regime_v2.py VA_s197 VAsx_s197 >> logs/sx_regime.log 2>&1; echo SX_DONE
