#!/bin/bash
# SSLP: SELF-SUPERVISED PRETRAINING of label members (never tested at label level; the 10-18 SSL test was an aux head on KD students).
# Phase 1: 4 epochs predicting future feature deltas (1/8/64 rows) only (--nolabel --ssl 1, fast path, no graph);
# Phase 2: LE8F label recipe (kd 0, 8 ep, train + V1x3) initialised from phase 1. Judge V2 vs LE8F same seed. Usage: job_sslp.sh SEED [TEACHERFILE]
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
s=$1; T=${2:-data/train_tch10.npy}
L="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher $T --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --nseq 0"
python train.py --name SSLP1_s$s $L --epochs 4 --evals 1 --nolabel --ssl 1 --fast 1 --seed $s > logs/SSLP1_s$s.log 2>&1 || { echo SSLP_FAIL_s$s >> logs/queue_lab.out; exit 1; }
python train.py --name SSLP_s$s $L --epochs 8 --evals 4 --graph 1 --init runs/SSLP1_s${s}_last.pt --seed $s > logs/SSLP_s$s.log 2>&1 || { echo SSLP_FAIL_s$s >> logs/queue_lab.out; exit 1; }
python plots/v2abs.py SSLP_s$s > logs/sslp_s$s.log 2>&1
echo SSLP_DONE_s$s >> logs/queue_lab.out
