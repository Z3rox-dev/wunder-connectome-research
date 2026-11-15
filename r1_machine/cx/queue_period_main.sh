#!/bin/bash
# After the RT51 chain: two more --period seeds (s500/s600, paired with LE8F_s500/s600) for statistical power. Writes PERIODM_DONE / PERIODM_FAIL.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
n0=$(grep -cxE 'RT51_(DONE|FAIL)' logs/queue_lab.out)

K="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq 0 --graph 1 --period 1"
for s in 500 600; do python train.py --name LE8P_s$s $K --seed $s > logs/LE8P_s$s.log 2>&1 & sleep 60; done; wait
[ -f runs/LE8P_s500.pt ] && [ -f runs/LE8P_s600.pt ] || { echo PERIODM_FAIL >> logs/queue_lab.out; exit 1; }
python plots/period_eval.py LE8P_s500 LE8P_s600 > logs/period_main.log 2>&1
echo PERIODM_DONE >> logs/queue_lab.out
