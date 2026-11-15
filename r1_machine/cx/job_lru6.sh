#!/bin/bash
# LRU WEIGHT in the B teacher (support-2, local analog): LE8LRU s400/s500/s600 (serial), teacher LT + 6 LRU -> lx students STLTL6 s96/s197
# vs STLTL (LT + 3 LRU; pair r3 .4382) and STLT (.4354). Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in 400 500 600; do ./queue_lab.sh LE8LRU 0 "--epochs 8 --cell lru-N128 --hid 256 --layers 3 --graph 1 --compile 0" $s; done
python teacher.py LTLL6 LE8F_s96 LE8F_s197 LE8F_s300 LE8F_s400 LE8F_s500 LE8F_s600 LE8TCN_s96 LE8TCN_s197 LE8TCN_s300 LE8TCN_s400 LE8TCN_s500 LE8LRU_s96 LE8LRU_s197 LE8LRU_s300 LE8LRU_s400 LE8LRU_s500 LE8LRU_s600 > logs/teacher_LTLL6.log 2>&1
grep -q DONE logs/teacher_LTLL6.log || { echo LRU6_FAIL >> logs/queue_lab.out; exit 1; }
SK="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchLTLL6.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --graph 1 --sx 256,2048"
python train.py --name STLTL6_s96 $SK --seed 96 > logs/STLTL6_s96.log 2>&1 &
sleep 60
python train.py --name STLTL6_s197 $SK --seed 197 > logs/STLTL6_s197.log 2>&1 &
wait
python eval_mix.py STLTL6_s96 STLTL6_s197 > logs/lru6_eval.log 2>&1
{ python plots/v2abs.py STLTL6_s96 STLTL6_s197 STLTL_s96 STLTL_s197; python plots/v2ens.py STLTL6_s96+STLTL6_s197 STLTL_s96+STLTL_s197 STLT_s96+STLT_s197; } > logs/lru6.log 2>&1
echo LRU6_DONE >> logs/queue_lab.out
