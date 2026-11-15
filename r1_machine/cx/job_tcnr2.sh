#!/bin/bash
# RT67 B side: production TCN label members with RB targets (= LE8TCNA recipe + --rblab data/train_rb5.npy --rba 0.5), 2 seeds in parallel.
# Usage: job_tcnr2.sh SEED_A SEED_B. Waits RB5_DONE. Markers TCNR2_<seed>_DONE / TCNR2_FAIL. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
until grep -qxE 'RB5_(DONE|FAIL)' logs/queue_lab.out; do sleep 60; done
grep -qx RB5_FAIL logs/queue_lab.out && { echo TCNR2_FAIL >> logs/queue_lab.out; exit 1; }
K="--addvalid all --vrep 3 --cell tcn --hid 256 --layers 11 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 1 --nseq 0 --rblab data/train_rb5.npy --rba 0.5 --graph 1"
for s in "$@"; do python train.py --name LE8TCNRA_s$s $K --seed $s > logs/LE8TCNRA_s$s.log 2>&1 & sleep 60; done; wait
for s in "$@"; do [ -s runs/LE8TCNRA_s$s.pt ] && echo TCNR2_${s}_DONE >> logs/queue_lab.out || echo TCNR2_FAIL >> logs/queue_lab.out; done
