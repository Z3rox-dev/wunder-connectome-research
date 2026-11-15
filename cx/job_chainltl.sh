#!/bin/bash
# LOCAL ANALOG OF RT42 vs RT32 (support-2): teacher LT (6 LE8F + 5 LE8TCN) + 3 LE8LRU -> lx students (sx, V1x3, 14 ep, --graph 1) STLTL_s96/s197
# vs STLT_s96/s197 (teacher LT; .6920/.6908, r3 .4347/.4352). Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python teacher.py LTLL LE8F_s96 LE8F_s197 LE8F_s300 LE8F_s400 LE8F_s500 LE8F_s600 LE8TCN_s96 LE8TCN_s197 LE8TCN_s300 LE8TCN_s400 LE8TCN_s500 LE8LRU_s96 LE8LRU_s197 LE8LRU_s300 > logs/teacher_LTLL.log 2>&1
grep -q DONE logs/teacher_LTLL.log || { echo CHAINLTL_FAIL >> logs/queue_lab.out; exit 1; }
SK="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchLTLL.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --graph 1 --sx 256,2048"
python train.py --name STLTL_s96 $SK --seed 96 > logs/STLTL_s96.log 2>&1 &
sleep 60
python train.py --name STLTL_s197 $SK --seed 197 > logs/STLTL_s197.log 2>&1 &
wait
python eval_mix.py STLTL_s96 STLTL_s197 STLT_s96 STLT_s197 > logs/chainltl_eval.log 2>&1
{ python plots/v2abs.py STLTL_s96 STLTL_s197 STLT_s96 STLT_s197; python plots/v2ens.py STLTL_s96+STLTL_s197 STLT_s96+STLT_s197; } > logs/chainltl.log 2>&1
echo CHAINLTL_DONE >> logs/queue_lab.out
