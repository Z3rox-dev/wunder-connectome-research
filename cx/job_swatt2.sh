#!/bin/bash
# PROPER SWA (constant LR in the averaging phase) under PERIOD SHIFT (support-3): train-only kr students of teacher TT4 with --swa 0.5 --swalr 3e-4
# -> STTS s96/s197 (final + _swa) vs STT .6930/.6927 on all valid. Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SK="--addvalid v1 --vrep 0 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchTT4.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 2 --graph 1 --swa 0.5 --swalr 0.0003"
python train.py --name STTS_s96 $SK --seed 96 > logs/STTS_s96.log 2>&1 &
sleep 60
python train.py --name STTS_s197 $SK --seed 197 > logs/STTS_s197.log 2>&1 &
wait
python eval_mix.py STTS_s96_swa STTS_s197_swa STTS_s96 STTS_s197 STT_s96 STT_s197 > logs/swatt2.log 2>&1
echo SWATT2_DONE >> logs/queue_lab.out
