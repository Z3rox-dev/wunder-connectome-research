#!/bin/bash
# CUDA-GRAPH TRAINING VALIDATION (main): LE8T recipe s300 with --graph 1, chunk 1000 (GV1) and 2000 (GV2) -> must match FV1 .6956/.6878, FV2 .6935/.6868.
cd /workspace/cx; export CX_FASTSCAN=1
./queue_lab.sh GV1 0 "--epochs 8 --vrep 0 --graph 1 --teacher data/train_tch10.npy" 300 &
sleep 60
./queue_lab.sh GV2 0 "--epochs 8 --vrep 0 --graph 1 --chunk 2000 --teacher data/train_tch10.npy" 300 &
wait
echo GV_DONE >> logs/queue_lab.out
