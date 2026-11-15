#!/bin/bash
# FAMILY MIX on the A side (idea from clean-room 1: EMA+GRU pair >> same-family): LRU students of the SAME in-period teacher E8 (A recipe, no sx)
# STE8LR_s<seed> vs minGRU STE8_s96/197/300/400 on V2: mixed pairs (minGRU+LRU) vs same-family pairs. LRU C kernel exists (mgu16l) -> zero site cost.
# Usage: job_ste8lr.sh SEED1 SEED2. Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SK="--addvalid v1 --vrep 3 --cell lru-N96 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchE8.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 0 --evals 4 --graph 1"
for s in "$@"; do
  python train.py --name STE8LR_s$s $SK --seed $s > logs/STE8LR_s$s.log 2>&1 || { echo STE8LR_FAIL >> logs/queue_lab.out; exit 1; }
done
echo STE8LR_TRAIN_DONE_$1 >> logs/queue_lab.out
