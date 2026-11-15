#!/bin/bash
# MARKET-SPEED (time-warp) augmentation test: $1 = comma list of SET:SEED:TW (SET = kr small-tick proxy VAkr | lx large-tick proxy VAlx), $2 = teacher.
# Judge V2 per regime vs the same-seed base (VAkr_s / VAlx_s). Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=$2; runs=""
K="--addvalid v1 --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --compile 1 --evals 4 --maskw data/train_pm.npy --teacher $T --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
for spec in $(echo $1 | tr ',' ' '); do
  IFS=: read set s tw <<< "$spec"; tg=$(echo $tw | tr -d '.'); n=VA${set}TW${tg}_s$s; extra=""; [ "$set" = lx ] && extra="--sx 256,2048"
  python train.py --name $n $K $extra --seed $s --tw $tw --twp 0.5 > logs/$n.log 2>&1 &
  runs="$runs $n"; sleep 90
done
wait
tag=$(echo $1 | tr ',:.' '_--')
python eval_mix.py $runs > logs/tw_eval_$tag.log 2>&1
for r in $runs; do b=VAkr; [[ $r == VAlx* ]] && b=VAlx; python plots/regime4_v2.py ${b}_s${r##*_s} $r >> logs/tw_regime_$tag.log 2>&1; done
echo TW_DONE > logs/queue_tw_$tag.out
