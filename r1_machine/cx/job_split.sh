#!/bin/bash
# STUDENT-ALLOCATION test (distillation literature: Hydra/Allen-Zhu: keep ensemble diversity): two teachers from DISJOINT halves of the train-only members,
# one student each (STETT recipe, 14 ep), pair averaged, judged on ALL valid vs pairs of students of the full 6-member ETT teacher.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
fail() { echo SPLIT_FAIL >> logs/queue_lab.out; exit 1; }
for T in ETA ETB; do ln -sf /dev/shm/train_tch$T.npy data/train_tch$T.npy; ln -sf /dev/shm/valid_tch$T.npy data/valid_tch$T.npy; done
python teacher.py ETA LE8T_s300 LE8T_s400 LE8T_s500 > logs/teacher_ETA.log 2>&1 || fail
python teacher.py ETB LE8T_s600 LE8TF2_s900 LE8TF2_s1000 > logs/teacher_ETB.log 2>&1 || fail
grep -q DONE logs/teacher_ETA.log && grep -q DONE logs/teacher_ETB.log || fail
echo TEACHER_SPLIT_DONE >> logs/queue_lab.out
X="--subset data/subset_all.npy --addvalid all --vrep 0 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --fast 1 --graph 1"
python train.py --name STETA_s96 $X --teacher /dev/shm/train_tchETA.npy --seed 96 > logs/STETA_s96.log 2>&1 & sleep 60
python train.py --name STETB_s197 $X --teacher /dev/shm/train_tchETB.npy --seed 197 > logs/STETB_s197.log 2>&1 & wait
for n in STETA_s96 STETB_s197; do [ -f runs/${n}_last.pt ] || fail; done
python eval_mix.py STETA_s96 STETB_s197 > /dev/null 2>&1
python plots/allvalid_ens.py STETA_s96+STETB_s197 STETT_s96+STETT_s197 STETT_s300+STETT_s400 STETA_s96 STETB_s197 STETT_s96 STETT_s197 > logs/split.log 2>&1
echo SPLIT_DONE >> logs/queue_lab.out
