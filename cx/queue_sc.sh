#!/bin/bash
# Per-sequence Pearson loss test (--seqcorr 1.0; idea from a public Connectome repo README: 'sequence-level Pearson loss'). SEED given as $1, teacher path as $2.
# VAkrSC (small-tick set) vs VAkr, VAlxSC (large set) vs VAlx, same seed. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=$1; T=$2
K="--addvalid v1 --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher $T --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed $S --seqcorr 1.0"
python train.py --name VAkrSC_s$S $K > logs/VAkrSC_s$S.log 2>&1 &
sleep 90; python train.py --name VAlxSC_s$S $K --sx 256,2048 > logs/VAlxSC_s$S.log 2>&1 &
wait
python eval_mix.py VAkrSC_s$S VAlxSC_s$S > logs/sc_eval_s$S.log 2>&1
python plots/regime4_v2.py VAkr_s$S VAkrSC_s$S > logs/sc_regime_s$S.log 2>&1; python plots/regime4_v2.py VAlx_s$S VAlxSC_s$S >> logs/sc_regime_s$S.log 2>&1
echo SC_DONE > logs/queue_sc_s$S.out
