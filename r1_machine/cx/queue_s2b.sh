#!/bin/bash
# Support box 2: after queue_s2a.sh, VAlxO_s197 (large set, large-tick train seqs x2) = seed replica of main's VAlxO_s96. Never stops any machine; never submits.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q S2A_DONE logs/queue_s2a.out 2>/dev/null; do sleep 60; done
K="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name VAlxO_s197 $K --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --subset data/subset_fit_big2.npy --seed 197 > logs/VAlxO_s197.log 2>&1
python eval_mix.py VAlxO_s197 > logs/ov2_eval.log 2>&1; python plots/regime4_v2.py VAlx_s197 VAlxO_s197 > logs/ov2_regime.log 2>&1
echo S2B_DONE > logs/queue_s2b.out
