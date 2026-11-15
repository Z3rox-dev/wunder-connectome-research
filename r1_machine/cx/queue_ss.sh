#!/bin/bash
# SHORT slow-context for the small-tick set (small ticks want sharp/recent info; long sx 256,2048 hurt them): VAkrS16 = VAkr recipe + --sx 16,64. SEED $1, teacher $2.
# Judge V2 ticks .125/.241/.469 vs VAkr same seed. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=$1; T=$2
K="--addvalid v1 --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher $T --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed $S"
python train.py --name VAkrS16_s$S $K --sx 16,64 > logs/VAkrS16_s$S.log 2>&1
python eval_mix.py VAkrS16_s$S > logs/ss_eval_s$S.log 2>&1; python plots/regime4_v2.py VAkr_s$S VAkrS16_s$S > logs/ss_regime_s$S.log 2>&1
echo SS_DONE > logs/queue_ss_s$S.out
