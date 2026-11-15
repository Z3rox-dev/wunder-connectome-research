#!/bin/bash
# TEACHER REBUILD from label-level (kd 0) models with a better inductive bias. $1 teacher suffix S (files in /dev/shm via data/ symlinks);
# $2 existing member runs; $3 prefix of new 100%-data label members, seeds $4, flags $5 ('~' -> ','); waits for PID $6 if given.
# Then KD students with the VAkr recipe (seeds 96 197) on the new teacher -> logs/tch_v2_S.log. Sequential (main disk). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=$1; mem="$2"; P=$3; SEEDS=$4; EXTRA=${5//\~/,}
[ -n "$6" ] && while kill -0 $6 2>/dev/null; do sleep 60; done
K="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4"
for s in $SEEDS; do
  [ -f runs/${P}_s$s.pt ] || python train.py --name ${P}_s$s $K $EXTRA --seed $s > logs/${P}_s$s.log 2>&1
  mem="$mem ${P}_s$s"
done
ln -sf /dev/shm/train_tch$S.npy data/train_tch$S.npy; ln -sf /dev/shm/valid_tch$S.npy data/valid_tch$S.npy
python teacher.py $S $mem > logs/teacher_$S.log 2>&1
python eval_mix.py $mem > logs/tch_members_eval_$S.log 2>&1; python plots/v2abs.py $mem > logs/tch_members_$S.log 2>&1
SK="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch$S.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4"
st=""
for s in 96 197; do python train.py --name ST${S}_s$s $SK --seed $s > logs/ST${S}_s$s.log 2>&1; st="$st ST${S}_s$s"; done
python eval_mix.py $st > logs/tch_eval_$S.log 2>&1; python plots/v2abs.py $st > logs/tch_v2_$S.log 2>&1
echo TCH_${S}_DONE >> logs/queue_lab.out
