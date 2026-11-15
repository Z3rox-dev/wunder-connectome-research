#!/bin/bash
# RANDOM-WINDOW training test (wnn1 11th-place finding): $1 = comma list of NAME:SET:SEED:WIN:BURN:WBS (SET kr = small-tick proxy VAkr, lx = large proxy VAlx), $2 = teacher.
# Judge V2 per regime vs same-seed base. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=$2; runs=""
K="--addvalid v1 --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --compile 1 --evals 4 --maskw data/train_pm.npy --teacher $T --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
for spec in $(echo $1 | tr ',' ' '); do
  IFS=: read n set s win burn wbs <<< "$spec"; extra=""; [ "$set" = lx ] && extra="--sx 256,2048"
  HP="--kdreg 0.5,0.5,0.5,3 --kd 20 --wd 0.03 --hier 96 --mse 0.05"; [ "$set" = hp ] && extra="$HP"; [ "$set" = hpsx ] && extra="$HP --sx 128,1024"
  python train.py --name ${n}_s$s $K $extra --seed $s --win $win --burn $burn --wbs $wbs > logs/${n}_s$s.log 2>&1 &
  runs="$runs ${n}_s$s"; sleep 120
done
wait
tag=$(echo $1 | cut -d: -f1,3 | tr ',:' '_-')$(date +%H%M)
python eval_mix.py $runs > logs/win_eval_$tag.log 2>&1
for r in $runs; do b=VAkr; [[ $r == VAlx* || $r == HPW* ]] && b=VAlx; python plots/regime4_v2.py ${b}_s${r##*_s} $r >> logs/win_regime.log 2>&1; done
echo WIN_DONE >> logs/queue_win.out
