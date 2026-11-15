#!/bin/bash
# Local search around HP07 on the LARGE SET proxy (train + V1 x3): $1 = comma list of idx:seed (configs in hp_n.txt), $2 = teacher path.
# Judge V2 large tick (r3) vs VAlx same seed (HP07 itself: +.0013 s96 / +.0011 s197 / +.0018 s300). Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=$2; runs=""
for js in $(echo $1 | tr ',' ' '); do
  k=${js%%:*}; s=${js#*:}; line=$(sed -n "$((k + 1))p" hp_n.txt); n=${line%%|*}; args=${line#*|}
  python train.py --name ${n}_s$s --addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --compile 1 --evals 4 --maskw data/train_pm.npy --teacher $T --unmix 1 --sside 48 --seed $s $args > logs/${n}_s$s.log 2>&1 &
  runs="$runs ${n}_s$s"; sleep 90
done
wait
tag=$(echo $1 | tr ',:' '_-')
python eval_mix.py $runs > logs/hpn_eval_$tag.log 2>&1
for r in $runs; do python plots/regime4_v2.py VAlx_s${r##*_s} $r >> logs/hpn_regime_$tag.log 2>&1; done
echo HPN_DONE > logs/queue_hpn_$tag.out
