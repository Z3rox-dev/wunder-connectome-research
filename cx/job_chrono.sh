#!/bin/bash
# minGRU students are capped in long quiet stretches (large tick, >200 rows since quote change: STLTL .345-.353 vs LRU member .364).
# Test chrono init of the minGRU update gates (memories log-uniform up to 2000 rows; Tallec & Ollivier 2018) for lx students of teacher LTLL:
# STLTLC s96/s197 vs STLTL (r3 .4385/.4371, quiet .3525/.3449). Runs next to the LRU job on this GPU. Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SK="--addvalid v1 --vrep 3 --cell mingru-H192-c2000 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchLTLL.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --graph 1 --sx 256,2048"
for s in 96 197; do python train.py --name STLTLC_s$s $SK --seed $s > logs/STLTLC_s$s.log 2>&1; done
python eval_mix.py STLTLC_s96 STLTLC_s197 > logs/chrono_eval.log 2>&1
{ python plots/v2abs.py STLTLC_s96 STLTLC_s197 STLTL_s96 STLTL_s197; python plots/v2ens.py STLTLC_s96+STLTLC_s197 STLTL_s96+STLTL_s197; python plots/lru_where.py STLTLC_s96 STLTLC_s197 STLTL_s96 STLTL_s197; } > logs/chrono.log 2>&1
echo CHRONO_DONE >> logs/queue_lab.out
