#!/bin/bash
# Additivity check for RT5: HP07 large-set params + large-tick gen-2 teacher LG (proxy) vs VAlx / VAlxG / HP07, seed $1. Never stops any machine; never submits.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=$1
python train.py --name HP07LG_s$S --addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchLG.npy --unmix 1 --sside 48 --seed $S --lr 0.001 --kd 20 --kdreg 0.5,0.5,0.5,3 --dist 1.0 --sx 128,1024 --wd 0.03 --hier 96 --mse 0.05 > logs/HP07LG_s$S.log 2>&1
python eval_mix.py HP07LG_s$S > logs/hp7lg_eval_s$S.log 2>&1; python plots/regime4_v2.py VAlx_s$S HP07LG_s$S > logs/hp7lg_regime_s$S.log 2>&1
echo HP7LG_DONE > logs/queue_hp7lg_s$S.out
