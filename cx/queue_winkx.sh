#!/bin/bash
# Exploration on top of the SMALL-TICK proxy VAkr (kd 30, kdreg .5,.5,.5,2, hier 128): $1 = comma list of NAME:SEED:EXTRA (+ = space), $2 = teacher. Windows only if EXTRA has --win.
# Judge absolute V2 per regime (plots/v2abs.py) vs HPW1k same seed. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=$2; runs=""
K="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher $T --unmix 1 --sside 48 --lr 0.001 --kd 30 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4"
for spec in $(echo $1 | tr ',' ' '); do
  IFS=: read n s extra <<< "$spec"; extra=$(echo "$extra" | tr '+' ' ')
  python train.py --name ${n}_s$s $K --seed $s $extra > logs/${n}_s$s.log 2>&1 &
  runs="$runs ${n}_s$s"; sleep 120
done
wait
python eval_mix.py $runs > logs/winkx_eval_$(date +%H%M).log 2>&1; python plots/v2abs.py $runs >> logs/winkx_v2.log 2>&1
echo WINKX_DONE >> logs/queue_winkx.out
