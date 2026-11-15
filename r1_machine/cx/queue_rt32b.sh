#!/bin/bash
# RT32b = RT32's exact recipe with NEW seeds (A: PA_s300/s400 of E8A; B: QB_s300/s400 of LTA + LX_s197) -> site noise between equivalent
# packages + a seed-robust final candidate. Rebuilds LTA (6 LE8A + 4 LE8TCNA). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
ln -sf /dev/shm/train_tchLTA.npy data/train_tchLTA.npy; ln -sf /dev/shm/valid_tchLTA.npy data/valid_tchLTA.npy
python teacher.py LTA LE8A_s96 LE8A_s197 LE8A_s300 LE8A_s400 LE8A_s500 LE8A_s600 LE8TCNA_s96 LE8TCNA_s197 LE8TCNA_s300 LE8TCNA_s400 > logs/teacher_LTA_rb.log 2>&1
grep -q DONE logs/teacher_LTA_rb.log || { echo RT32B_FAIL >> logs/queue_lab.out; exit 1; }
A="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchE8A.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1"
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchLTA.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1"
python train.py --name PA_s300 $A --seed 300 > logs/PA_s300.log 2>&1 &
sleep 60
python train.py --name PA_s400 $A --seed 400 > logs/PA_s400.log 2>&1 &
wait
python train.py --name QB_s300 $B --seed 300 > logs/QB_s300.log 2>&1 &
sleep 60
python train.py --name QB_s400 $B --seed 400 > logs/QB_s400.log 2>&1 &
wait
for f in PA_s300 PA_s400 QB_s300 QB_s400; do [ -s runs/${f}_last.pt ] || { echo RT32B_FAIL >> logs/queue_lab.out; exit 1; }; done
python make_csub6.py sub/RT32b --a runs/PA_s300_last.pt runs/PA_s400_last.pt --b runs/QB_s300_last.pt runs/QB_s400_last.pt runs/LX_s197_last.pt > logs/rt32b_build.log 2>&1 || { echo RT32B_FAIL >> logs/queue_lab.out; exit 1; }
ref311/bin/python check_submission.py sub/RT32b 40 > logs/check_RT32b_40.log 2>&1
cp sub/RT32b.zip /workspace/submission_RT32b_newseeds.zip && echo RT32B_DONE >> logs/queue_lab.out || echo RT32B_FAIL >> logs/queue_lab.out
