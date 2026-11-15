#!/bin/bash
# SPECULATIVE (decided by s2 XF test): A students trained FROM SCRATCH with the recency cross-fitted teacher E8AR (honest valid targets),
# then the F step with the same teacher -> PARR_s96/s197 -> PARRF_s96/s197. Writes PARR_DONE / PARR_FAIL. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchE8AR.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1"
H="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1"
for s in 96 197; do
  python train.py --name PARR_s$s $A --seed $s > logs/PARR_s$s.log 2>&1 && \
  python train.py --name PARRF_s$s $H --teacher /dev/shm/train_tchE8AR.npy --init runs/PARR_s${s}_last.pt --seed 7 > logs/PARRF_s$s.log 2>&1
done
[ -s runs/PARRF_s96_last.pt ] && [ -s runs/PARRF_s197_last.pt ] && echo PARR_DONE >> logs/queue_lab.out || echo PARR_FAIL >> logs/queue_lab.out
