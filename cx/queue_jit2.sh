#!/bin/bash
# Support box 2 (3rd slot, after KR25B_DONE): MARKET AUGMENTATION test, small-tick set. VAkrJ_s96 = VAkr recipe + --jit 0.2 vs VAkr_s96. Never stops any machine; never submits.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q KR25B_DONE logs/queue_kr25b.out 2>/dev/null; do sleep 60; done
K="--addvalid v1 --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 96"
python train.py --name VAkrJ_s96 $K --jit 0.2 > logs/VAkrJ_s96.log 2>&1
python eval_mix.py VAkrJ_s96 > logs/jit2_eval.log 2>&1; python plots/regime4_v2.py VAkr_s96 VAkrJ_s96 > logs/jit2_regime.log 2>&1
echo JIT2_DONE > logs/queue_jit2.out
