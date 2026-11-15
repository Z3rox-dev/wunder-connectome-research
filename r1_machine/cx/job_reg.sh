#!/bin/bash
# Transfer-robustness test (2026-11-05): regression head (--dist 0) vs LE8PCTL (15-bin head), same recipe, train-only, no hold.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
L="--addvalid v1 --vrep 0 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 0 --compile 1 --evals 4 --nseq 0 --fast 1 --graph 0 --maskw data/train_pm.npy"
for s in 300 400; do
  /venv/main/bin/python train.py --name LE8REG_s$s $L --seed $s > logs/LE8REG_s$s.log 2>&1 &
  sleep 30
done
wait
echo REG_DONE >> logs/queue_lab.out
