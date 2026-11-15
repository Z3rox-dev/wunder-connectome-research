#!/bin/bash
# HP07 follow-up (large set, consistent +.0012 r3 on 2 seeds). $1 = run name, $2 = seed, $3 = teacher, rest = args. Judge vs VAlx_s<seed> on V2 large tick.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=$1; S=$2; T=$3; shift 3
python train.py --name ${N}_s$S --addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher $T --unmix 1 --sside 48 --seed $S "$@" > logs/${N}_s$S.log 2>&1
python eval_mix.py ${N}_s$S > logs/hp7_eval_${N}_s$S.log 2>&1; python plots/regime4_v2.py VAlx_s$S ${N}_s$S > logs/hp7_regime_${N}_s$S.log 2>&1
echo HP7_DONE > logs/queue_hp7_${N}_s$S.out
