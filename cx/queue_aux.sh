#!/bin/bash
# Auxiliary training-only targets on the large-set proxy recipe (VAlx): $1 = name tag (A4 = --aux4, FS = --auxfs), $2 = seed, $3 = teacher, $4.. = flag + weight.
# Judge V2 (all regimes, large tick r3) vs VAlx same seed. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=VAlx$1_s$2; S=$2; T=$3; shift 3
python train.py --name $N --addvalid v1 --vrep 3 --sx 256,2048 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher $T --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed $S "$@" > logs/$N.log 2>&1
python eval_mix.py $N > logs/aux_eval_$N.log 2>&1; python plots/regime4_v2.py VAlx_s$S $N > logs/aux_regime_$N.log 2>&1
echo AUX_DONE > logs/queue_aux_$N.out
