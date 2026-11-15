#!/bin/bash
# PERIOD-ROBUST large set check: HP03 recipe (long memory sx 512,4096, lr 7e-4, kd 20, kdreg .5,.5,.5,2, hier 96, mse .05; normal training) and HP03Z (+ i1 book zeroed).
# $1 = comma list NAME:SEED (NAME HP03 or HP03Z), $2 = teacher. Judge per sub-market on V2 AND train-holdout (plots/cluster_dual.py) vs VAlx. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=$2; runs=""
K="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher $T --unmix 1 --sside 48 --lr 0.0007 --kd 20 --kdreg 0.5,0.5,0.5,2 --sx 512,4096 --wd 0.01 --hier 96 --dist 1.0 --mse 0.05 --compile 1 --evals 4"
for spec in $(echo $1 | tr ',' ' '); do
  IFS=: read n s <<< "$spec"; extra=""; [ "$n" = HP03Z ] && extra="--zero 52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95"
  python train.py --name ${n}_s$s $K $extra --seed $s > logs/${n}_s$s.log 2>&1 &
  runs="$runs ${n}_s$s"; sleep 120
done
wait
python eval_mix.py $runs > logs/hp3_eval_$(date +%H%M).log 2>&1
python plots/cluster_dual.py VAlx_s96,VAlx_s197 $runs >> logs/hp3_dual.log 2>&1; python plots/dual_check.py $runs >> logs/hp3_dual.log 2>&1
echo HP3_DONE >> logs/queue_hp3.out
