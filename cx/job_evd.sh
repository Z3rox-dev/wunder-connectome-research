#!/bin/bash
# EVENT-DIFF FEATURE test (support-2, local): lx students of teacher LTLL with --evd 1 (x - x at the last i0 quote change, 112 cols, into the slow-context
# projection) -> STLTLE s96/s197 vs STLTL (r3 .4385/.4371; quiet .3525/.3449) and LRU student STLTLR (quiet .358). Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SK="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchLTLL.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --graph 1 --sx 256,2048 --evd 1"
python train.py --name STLTLE_s96 $SK --seed 96 > logs/STLTLE_s96.log 2>&1 &
sleep 60
python train.py --name STLTLE_s197 $SK --seed 197 > logs/STLTLE_s197.log 2>&1 &
wait
python eval_mix.py STLTLE_s96 STLTLE_s197 > logs/evd_eval.log 2>&1
{ python plots/v2abs.py STLTLE_s96 STLTLE_s197 STLTL_s96 STLTL_s197; python plots/v2ens.py STLTLE_s96+STLTLE_s197 STLTL_s96+STLTL_s197; python plots/lru_where.py STLTLE_s96 STLTLE_s197 STLTL_s96 STLTL_s197; } > logs/evd.log 2>&1
echo EVD_DONE >> logs/queue_lab.out
