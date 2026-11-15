#!/bin/bash
# RT39 (site test of B diversity at equal kernel cost): A = RT32's PA_s96/s197; B = 4 students of width 160 (~75% kernel cost each):
# QB160_s96/s197 (lx recipe, teacher LTA = 6 LE8A + 4 LE8TCNA, rebuilt) + LX160_s96/s197 (lx recipe, old teacher tch12R2). --graph 1. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
python teacher.py LTA LE8A_s96 LE8A_s197 LE8A_s300 LE8A_s400 LE8A_s500 LE8A_s600 LE8TCNA_s96 LE8TCNA_s197 LE8TCNA_s300 LE8TCNA_s400 > logs/teacher_LTA_rebuild.log 2>&1
grep -q DONE logs/teacher_LTA_rebuild.log || { echo RT39_FAIL >> logs/queue_lab.out; exit 1; }
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H160 --layers 2 --hid 160 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1"
python train.py --name QB160_s96 $B --teacher /dev/shm/train_tchLTA.npy --seed 96 > logs/QB160_s96.log 2>&1 &
sleep 60
python train.py --name QB160_s197 $B --teacher /dev/shm/train_tchLTA.npy --seed 197 > logs/QB160_s197.log 2>&1 &
wait
python train.py --name LX160_s96 $B --teacher /dev/shm/train_tch12R2.npy --seed 96 > logs/LX160_s96.log 2>&1 &
sleep 60
python train.py --name LX160_s197 $B --teacher /dev/shm/train_tch12R2.npy --seed 197 > logs/LX160_s197.log 2>&1 &
wait
python make_csub6.py sub/RT39 --a runs/PA_s96_last.pt runs/PA_s197_last.pt --b runs/QB160_s96_last.pt runs/QB160_s197_last.pt runs/LX160_s96_last.pt runs/LX160_s197_last.pt > logs/rt39_build.log 2>&1
ref311/bin/python check_submission.py sub/RT39 40 > logs/check_RT39_40.log 2>&1
ref311/bin/python check_submission.py sub/RT32 40 > logs/check_RT32_40b.log 2>&1
cp sub/RT39.zip /workspace/submission_RT39_B4x160.zip && echo RT39_DONE >> logs/queue_lab.out
