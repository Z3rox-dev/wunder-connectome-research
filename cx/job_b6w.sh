#!/bin/bash
# RT40 prep (support-3): B students of width 128 (~53% kernel cost of 192): QB128 s96/197/300 (lx recipe, teacher LTA) + LX128 s96/197/300
# (lx recipe, old teacher tch12R2 = train_tch12 + valid_tch12R2). --graph 1. Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ln -sf train_tch12.npy data/train_tch12R2.npy
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H128 --layers 2 --hid 128 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1"
for job in "QB128 LTA 96 197" "QB128 LTA 300 0" "LX128 tch12R2 96 197" "LX128 tch12R2 300 0"; do set -- $job
  python train.py --name $1_s$3 $B --teacher data/train_tch$2.npy --seed $3 > logs/$1_s$3.log 2>&1 &
  [ "$4" != 0 ] && { sleep 60; python train.py --name $1_s$4 $B --teacher data/train_tch$2.npy --seed $4 > logs/$1_s$4.log 2>&1 & }
  wait
done
echo B6W_DONE >> logs/queue_lab.out
