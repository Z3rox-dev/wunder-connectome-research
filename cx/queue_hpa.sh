#!/bin/bash
# Random search on the SMALL-TICK SET recipe (proxy: VAkr = train + V1 x3, seed 96) - runs the configs in hp_a.txt with index in $1 (comma list), concurrently.
# $3 (optional): name of a training whose 'DONE best' must appear in logs before starting.  Judge V2 r0/r1/r2 vs VAkr_s96 (plots/regime4_v2.py).
# Never stops any machine; never submits.  usage: ./queue_hpa.sh 0,1,2 <teacher path> [wait_for_run]
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=$2; names=""
[ -n "$3" ] && until grep -q "DONE best" logs/$3.log 2>/dev/null; do sleep 60; done
for k in $(echo $1 | tr ',' ' '); do
  line=$(sed -n "$((k + 1))p" hp_a.txt); n=${line%%|*}; args=${line#*|}
  python train.py --name ${n}_s96 --addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --compile 1 --evals 4 --maskw data/train_pm.npy --teacher $T --unmix 1 --sside 48 --seed 96 $args > logs/${n}_s96.log 2>&1 &
  names="$names ${n}_s96"; sleep 90
done
wait
python eval_mix.py $names > logs/hpa_eval_$(echo $1 | tr ',' '_').log 2>&1
python plots/regime4_v2.py VAkr_s96 $names > logs/hpa_regime_$(echo $1 | tr ',' '_').log 2>&1
echo HPA_DONE > logs/queue_hpa_$(echo $1 | tr ',' '_').out
