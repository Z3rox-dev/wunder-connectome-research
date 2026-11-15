#!/bin/bash
# KD students with a given teacher: $1 name prefix, $2 teacher train path, $3 recipe (kr|lx), seeds $4 (sequential unless $5=par). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SK="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher $2 --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4"
[ "$3" = lx ] && SK="$SK --sx 256,2048"
runs=""
for s in $4; do
  if [ "$5" = par ]; then python train.py --name $1_s$s $SK --seed $s > logs/$1_s$s.log 2>&1 & sleep 90; else python train.py --name $1_s$s $SK --seed $s > logs/$1_s$s.log 2>&1; fi
  runs="$runs $1_s$s"
done
wait
python eval_mix.py $runs > logs/st_eval_$1.log 2>&1; python plots/v2abs.py $runs > logs/st_v2_$1.log 2>&1
echo ST_$1_DONE >> logs/queue_lab.out
