#!/bin/bash
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
until grep -q ABL_FINISHED_20261105 logs/queue_lab.out; do sleep 30; done
L="--addvalid v1 --vrep 0 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --teacher data/train_tch10.npy --kd 0 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --dist 1.0 --compile 1 --evals 2 --nseq 0 --fast 1 --maskw data/train_pm.npy --unmix 1 --sside 48 --hier 128"
run2() { n=$1; shift; for s in 300 400; do /venv/main/bin/python train.py --name ${n}_s$s "$@" --seed $s > logs/${n}_s$s.log 2>&1 & sleep 30; done; wait; }
run2 ABGRU $L --cell gru --graph 0
echo ABL2_FINISHED_20261105 >> logs/queue_lab.out
