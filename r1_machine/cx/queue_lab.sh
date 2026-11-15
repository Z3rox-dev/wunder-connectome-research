#!/bin/bash
# LABEL-LEVEL inductive-bias screen (no KD, data-limited regime): VA recipe --kd 0 on $2 train seqs + V1 x3, 14 ep, extra flags $3 ('~' -> ','), seeds $4 (sequential). Name $1. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EXTRA=${3//\~/,}
K="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq $2"
runs=""
for s in $4; do python train.py --name $1_s$s $K $EXTRA --seed $s > logs/$1_s$s.log 2>&1; runs="$runs $1_s$s"; done
python eval_mix.py $runs > logs/lab_eval_$1.log 2>&1; python plots/v2abs.py $runs > logs/lab_v2_$1.log 2>&1
echo LAB_$1_DONE >> logs/queue_lab.out
