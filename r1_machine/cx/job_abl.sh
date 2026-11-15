#!/bin/bash
# Transfer-penalty hunt (2026-11-05): one-component ablations of the LE8PCTL label-member recipe, fit only (no hold), seeds 300/400.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
until grep -q "DONE best" logs/BASEG_s300.log && grep -q "DONE best" logs/BASEG_s400.log; do sleep 30; done
L="--addvalid v1 --vrep 0 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --teacher data/train_tch10.npy --kd 0 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --dist 1.0 --compile 1 --evals 2 --nseq 0 --fast 1 --graph 1"
run2() { n=$1; shift; for s in 300 400; do /venv/main/bin/python train.py --name ${n}_s$s "$@" --seed $s > logs/${n}_s$s.log 2>&1 & sleep 30; done; wait; }
run2 ABNOUM $L --maskw data/train_pm.npy            # no unmix (and so no side/hier encoders)
run2 ABNOENC $L --unmix 1 --maskw data/train_pm.npy                        # no side/hier encoders
CX_NOPIN=1 run2 ABNOMASK $L --unmix 1 --sside 48 --hier 128                # no mask weights
echo ABL_FINISHED_20261105 >> logs/queue_lab.out
