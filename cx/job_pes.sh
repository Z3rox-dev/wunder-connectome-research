#!/bin/bash
# PES DIAGNOSTIC (Bai et al. NeurIPS 2021: memorisation of noisy labels concentrates near the output?): train-only label member 14 ep (V1 held out, best-by-V1 = early stop);
# then refit ONLY the head on V1 labels (1 ep) from the early-stopped (PHB) and the over-trained last (PHL) checkpoint; V2 decides: if PHL ~ PHB, memorisation sits in the head -> PES worth it.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
until grep -qx -E "LX_DONE_LE8M10|LX_FAIL_LE8M10" logs/queue_lab.out; do sleep 30; done
K="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher /dev/shm/train_tchETT.npy --kd 0 --unmix 1 --sside 48 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --fast 1 --graph 1"
python train.py --name LE14T_s96 $K --addvalid v1 --vrep 0 --epochs 14 --evals 7 --lr 0.001 --seed 96 > logs/LE14T_s96.log 2>&1 || { echo PES_FAIL >> logs/queue_lab.out; exit 1; }
python train.py --name PHB_s96 $K --validonly true --epochs 1 --lr 0.001 --evals 1 --trainp head --init runs/LE14T_s96.pt --seed 7 > logs/PHB_s96.log 2>&1 || { echo PES_FAIL >> logs/queue_lab.out; exit 1; }
python train.py --name PHL_s96 $K --validonly true --epochs 1 --lr 0.001 --evals 1 --trainp head --init runs/LE14T_s96_last.pt --seed 7 > logs/PHL_s96.log 2>&1 || { echo PES_FAIL >> logs/queue_lab.out; exit 1; }
echo PES_DONE >> logs/queue_lab.out
