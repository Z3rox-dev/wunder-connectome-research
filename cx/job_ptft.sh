#!/bin/bash
# SWAP2 sequential use: pretrain on swapped small-tick data only (i1 as target, 6 ep; large-tick draws get weight 0), then the plain LE8T recipe (8 ep) from that init.
# Usage: job_ptft.sh SEED... (2 at a time). Judge: cmp_g.py LE8PF LE8PCTL (same box). Markers X_PTFT_DONE / X_PTFT_FAIL.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
L="--addvalid v1 --vrep 0 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 1 --nseq 0 --fast 1 --graph 1 --maskw data/train_pm.npy"
S=("$@")
for ((i=0; i<${#S[@]}; i+=2)); do
  for s in ${S[i]} ${S[i+1]}; do (python train.py --name LE8PT_s$s $L --epochs 6 --swap2 1.0 --swap2reg 0,1,2 --seed $s > logs/LE8PT_s$s.log 2>&1 && \
     python train.py --name LE8PF_s$s $L --epochs 8 --init runs/LE8PT_s${s}_last.pt --seed $s > logs/LE8PF_s$s.log 2>&1) & sleep 60; done; wait
done
for s in "${S[@]}"; do [ -f runs/LE8PF_s${s}_last.pt ] || { echo X_PTFT_FAIL >> logs/queue_lab.out; exit 1; }; done
echo X_PTFT_DONE >> logs/queue_lab.out
