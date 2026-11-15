#!/bin/bash
# Random search on the LARGE SET recipe (proxy: train + V1 x3, seed 96) - runs the configs listed in hp_b.txt with index in $1 (comma list), 3 at a time.
# Judge V2 large tick vs VAlx_s96 (plots/regime4_v2.py r3). Never stops any machine; never submits.  usage: ./queue_hp.sh 0,1,2 <teacher path>
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=$2; names=""
for k in $(echo $1 | tr ',' ' '); do
  line=$(sed -n "$((k + 1))p" hp_b.txt); n=${line%%|*}; args=${line#*|}
  python train.py --name ${n}_s96 --addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher $T --unmix 1 --sside 48 --seed 96 $args > logs/${n}_s96.log 2>&1 &
  names="$names ${n}_s96"; sleep 90
done
wait
python eval_mix.py $names > logs/hp_eval_$(echo $1 | tr ',' '_').log 2>&1
python plots/regime4_v2.py VAlx_s96 $names > logs/hp_regime_$(echo $1 | tr ',' '_').log 2>&1
echo HP_DONE > logs/queue_hp_$(echo $1 | tr ',' '_').out
