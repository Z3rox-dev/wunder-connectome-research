#!/bin/bash
# SWA/SWAD for students (support-2, A-side local chain judge; Izmailov 2018, Cha et al. NeurIPS 2021 - flat minima generalise better under shift):
# kr students of teacher E8RY with --swa 0.6 (uniform weight average over the last 40% of batches) -> STE8YW s96/s197 (final and _swa)
# vs STE8Y pair .6927 (singles .6919/.6923). Waits for EVD_DONE. Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -qx EVD_DONE logs/queue_lab.out; do sleep 30; done
SK="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchE8RY.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --graph 1 --swa 0.6"
python train.py --name STE8YW_s96 $SK --seed 96 > logs/STE8YW_s96.log 2>&1 &
sleep 60
python train.py --name STE8YW_s197 $SK --seed 197 > logs/STE8YW_s197.log 2>&1 &
wait
python eval_mix.py STE8YW_s96_swa STE8YW_s197_swa STE8YW_s96 STE8YW_s197 > logs/swa_eval.log 2>&1
{ python plots/v2abs.py STE8YW_s96_swa STE8YW_s197_swa STE8YW_s96 STE8YW_s197 STE8Y_s96 STE8Y_s197; python plots/v2ens.py STE8YW_s96_swa+STE8YW_s197_swa STE8YW_s96+STE8YW_s197 STE8Y_s96+STE8Y_s197; } > logs/swa.log 2>&1
echo SWA_DONE >> logs/queue_lab.out
