#!/bin/bash
# Wider clamp of scaled row differences (--dclip 20 vs 5; observatory: clamp +-5 hits >1% of rows on 59 columns). SEED $1, teacher $2.
# VAkrDC20 vs VAkr (small-tick set), VAlxDC20 vs VAlx (large set). Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=$1; T=$2
K="--addvalid v1 --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher $T --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed $S --dclip 20"
python train.py --name VAkrDC20_s$S $K > logs/VAkrDC20_s$S.log 2>&1 &
sleep 90; python train.py --name VAlxDC20_s$S $K --sx 256,2048 > logs/VAlxDC20_s$S.log 2>&1 &
wait
python eval_mix.py VAkrDC20_s$S VAlxDC20_s$S > logs/dc_eval_s$S.log 2>&1
python plots/regime4_v2.py VAkr_s$S VAkrDC20_s$S > logs/dc_regime_s$S.log 2>&1; python plots/regime4_v2.py VAlx_s$S VAlxDC20_s$S >> logs/dc_regime_s$S.log 2>&1
echo DC_DONE > logs/queue_dc_s$S.out
