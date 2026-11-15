#!/bin/bash
# --tick member screen (LE8T recipe + tick-count categorical head). Usage: job_tick.sh TAG "EXTRA" SEED... ; marker TK_<TAG>_DONE/FAIL
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null || export PATH=/opt/conda/bin:$PATH; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
T=$1; X=$2; shift 2
L="--addvalid v1 --vrep 0 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --evals 4 --nseq 0 --fast 1 --graph 0 --maskw data/train_pm.npy --tick 1 $X"
S=("$@")
for ((i=0; i<${#S[@]}; i+=2)); do
  for s in ${S[i]} ${S[i+1]}; do python train.py --name LE8${T}_s$s $L --seed $s > logs/LE8${T}_s$s.log 2>&1 & sleep 60; done; wait
done
runs=""; for s in "${S[@]}"; do [ -f runs/LE8${T}_s${s}_last.pt ] || { echo TK_${T}_FAIL >> logs/queue_lab.out; exit 1; }; runs="$runs LE8${T}_s${s}_last"; done
python plots/q_tick.py $runs > logs/q_tick_$T.log 2>&1 && echo TK_${T}_DONE >> logs/queue_lab.out || echo TK_${T}_FAIL >> logs/queue_lab.out
