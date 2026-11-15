#!/bin/bash
# Transfer-penalty hunt (2026-11-05): baseline-like vanilla GRU (2x128, raw inputs, linear head) on fit only (no hold).
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
B="--addvalid v1 --vrep 0 --cell gru --layers 2 --hid 128 --bs 16 --chunk 1000 --epochs 8 --kd 0 --lr 0.001 --dist 0 --nodiff --compile 1 --evals 2 --nseq 0 --fast 1 --graph 0"
/venv/main/bin/python train.py --name BASEG_s300 $B --seed 300 > logs/BASEG_s300.log 2>&1 & sleep 30
/venv/main/bin/python train.py --name BASEG_s400 $B --seed 400 > logs/BASEG_s400.log 2>&1 &
wait; echo BASEG_FINISHED_20261105 >> logs/queue_lab.out
