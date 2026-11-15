#!/bin/bash
# DATA PRUNING (Swayamdipta 2020 dataset cartography; Paul 2021 data diet): label members without the 10% least predictable train sequences per regime
# (ETT teacher in-sample corr) vs a size-matched random removal; LE8F recipe (+V1x3), s96/s197, V2. After ETTS on main.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
until grep -qx -E "ETTS_DONE|ETTS_FAIL" logs/queue_lab.out; do sleep 60; done
L="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq 0 --fast 1 --graph 1"
for N in LE8PR:subset_prune10 LE8RN:subset_rnd90; do n=${N%%:*}; f=${N##*:}
  python train.py --name ${n}_s96 $L --subset data/$f.npy --seed 96 > logs/${n}_s96.log 2>&1 & sleep 60
  python train.py --name ${n}_s197 $L --subset data/$f.npy --seed 197 > logs/${n}_s197.log 2>&1 & wait
done
python eval_mix.py LE8PR_s96 LE8PR_s197 LE8RN_s96 LE8RN_s197 > /dev/null 2>&1
{ python plots/v2abs.py LE8PR_s96 LE8PR_s197 LE8RN_s96 LE8RN_s197 LE8F_s96 LE8F_s197; python plots/r3_cluster.py LE8PR_s96 LE8PR_s197 LE8RN_s96 LE8RN_s197; } > logs/prune.log 2>&1
echo PRUNE_DONE >> logs/queue_lab.out
