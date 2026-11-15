#!/bin/bash
# Period-robustness variants on top of the HP03 recipe (normal training): $1 = comma list NAME:SEED:EXTRA ('+' = space, '~' = ','), $2 = teacher.
# Judge per sub-market on V2 (c0/c2 trusted, c1 misleading) AND train-holdout (plots/cluster_dual.py, dual_check.py). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=$2; runs=""
K="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher $T --unmix 1 --sside 48 --lr 0.0007 --kd 20 --kdreg 0.5,0.5,0.5,2 --sx 512,4096 --wd 0.01 --hier 96 --dist 1.0 --mse 0.05 --compile 1 --evals 4"
for spec in $(echo $1 | tr ',' ' '); do
  IFS=: read n s extra <<< "$spec"; extra=$(echo "$extra" | tr '+~' ' ,')
  python train.py --name ${n}_s$s $K --seed $s $extra > logs/${n}_s$s.log 2>&1 &
  runs="$runs ${n}_s$s"; sleep 120
done
wait
python eval_mix.py $runs > logs/hp3x_eval_$(date +%H%M).log 2>&1
python plots/cluster_dual.py VAlx_s96,VAlx_s197 $runs >> logs/hp3x_dual.log 2>&1; python plots/dual_check.py $runs >> logs/hp3x_dual.log 2>&1
echo HP3X_DONE >> logs/queue_hp3x.out
