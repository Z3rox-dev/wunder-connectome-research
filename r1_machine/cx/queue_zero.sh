#!/bin/bash
# Main box (after large-set v3 proxies): NOISE-REMOVAL test in the forward proxy: VAz_s96/s197 = VA recipe with the low-importance inputs removed (i1 book prices+volumes 52-95, a1, a5, a7 zeroed; i1 trades kept). Judge on V2 vs VA_s96/VA_s197. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q LXV3_DONE logs/queue_lxv3.out 2>/dev/null; do sleep 120; done
H="--addvalid v1 --vrep 3 --zero 52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,105,109,111 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name VAz_s96 $H --seed 96 > logs/VAz_s96.log 2>&1 &
sleep 120; python train.py --name VAz_s197 $H --seed 197 > logs/VAz_s197.log 2>&1 &
wait
python eval_mix.py VAz_s96 VAz_s197 > logs/zero_eval.log 2>&1
python paired_boot.py VA_s96 VAz_s96 > logs/zero_boot1.log 2>&1; python paired_boot.py VA_s197 VAz_s197 > logs/zero_boot2.log 2>&1
python plots/regime_v2.py VA_s96 VAz_s96 > logs/zero_regime.log 2>&1; python plots/regime_v2.py VA_s197 VAz_s197 >> logs/zero_regime.log 2>&1; echo ZERO_DONE
