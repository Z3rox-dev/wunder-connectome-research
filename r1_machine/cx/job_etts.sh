#!/bin/bash
# DOES A SMALL-TICK TEACHER GAIN FROM S6 REACH THE STUDENTS OUT OF PERIOD? Train-only teacher ETTS = ETT (6 train-only minGRU members) + 2 train-only S6 members
# (LE5ST, 5 ep; weight 2/8 = .25) -> students STETTS s96/s197 (STETT recipe) judged on ALL valid vs STETT.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
fail() { echo ETTS_FAIL >> logs/queue_lab.out; exit 1; }
until grep -qx -E "LX_DONE_LE5ST|LX_FAIL_LE5ST" logs/queue_lab.out && [ -f runs/LE5ST_s197.pt ]; do sleep 60; done
grep -qx LX_FAIL_LE5ST logs/queue_lab.out && fail
ln -sf /dev/shm/train_tchETTS.npy data/train_tchETTS.npy; ln -sf /dev/shm/valid_tchETTS.npy data/valid_tchETTS.npy
python teacher.py ETTS LE8T_s300 LE8T_s400 LE8T_s500 LE8T_s600 LE8TF2_s900 LE8TF2_s1000 LE5ST_s96 LE5ST_s197 > logs/teacher_ETTS.log 2>&1 || fail
grep -q DONE logs/teacher_ETTS.log || fail
X="--subset data/subset_all.npy --addvalid all --vrep 0 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchETTS.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --fast 1 --graph 1"
python train.py --name STETTS_s96 $X --seed 96 > logs/STETTS_s96.log 2>&1 & sleep 60
python train.py --name STETTS_s197 $X --seed 197 > logs/STETTS_s197.log 2>&1 & wait
for s in 96 197; do [ -f runs/STETTS_s${s}_last.pt ] || fail; done
python eval_mix.py STETTS_s96 STETTS_s197 LE5ST_s96 LE5ST_s197 > /dev/null 2>&1
python plots/allvalid_ens.py STETT_s96+STETT_s197 STETT_s300+STETT_s400 STETTS_s96+STETTS_s197 STETT_s96 STETT_s197 STETTS_s96 STETTS_s197 > logs/etts.log 2>&1
echo ETTS_DONE >> logs/queue_lab.out
