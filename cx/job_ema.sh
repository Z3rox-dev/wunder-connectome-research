#!/bin/bash
# EMA CONTEXT at LABEL-MEMBER level (10-29, Discord rumour "EMAs + financial features -> .67"; sx = [x - EMA_tau(x), EMA_tau(|dx|)] of the 112 cols):
# train-only LE8T recipe + --sx TAUS (never tested on label members; students only). Judge: all valid vs LE8T same seeds, per regime.
# Usage: job_ema.sh TAUS EPOCHS TAG SEED_A SEED_B ; marker EMA_DONE / EMA_FAIL
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
L="--addvalid v1 --vrep 0 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs $2 --teacher ${TCH:-data/train_tch10.npy} --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq 0 --fast 1 --graph ${GRAPH:-1} --maskw data/train_pm.npy --sx $1"
for s in $4 $5; do python train.py --name LE8$3_s$s $L --seed $s > logs/LE8$3_s$s.log 2>&1 & sleep 60; done; wait
for s in $4 $5; do [ -f runs/LE8$3_s${s}_last.pt ] || { echo EMA_FAIL >> logs/queue_lab.out; exit 1; }; done
python eval_mix.py LE8$3_s$4 LE8$3_s$5 > logs/eval_LE8$3.log 2>&1
echo EMA_DONE >> logs/queue_lab.out
