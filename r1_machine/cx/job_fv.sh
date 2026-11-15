#!/bin/bash
# FAST-TRAINING VALIDATION (main): LE8T recipe (train-only label member, kd 0, 8 ep) with --fast 1 (fused AdamW, compiled losses, Triton minGRU
# scan, no per-chunk syncs, pinned async batches) at chunk 1000 (FV1) and chunk 2000 (FV2), seed 300 -> must match LE8T_s300 (V1 .6937 / V2 .6868).
cd /workspace/cx
./queue_lab.sh FV1 0 "--epochs 8 --vrep 0 --fast 1 --teacher data/train_tch10.npy" 300 &
sleep 60
./queue_lab.sh FV2 0 "--epochs 8 --vrep 0 --fast 1 --chunk 2000 --teacher data/train_tch10.npy" 300 &
wait
echo FV_DONE >> logs/queue_lab.out
