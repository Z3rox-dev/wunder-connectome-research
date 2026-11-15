#!/bin/bash
# RT42 = RT32 with the B teacher LTA -> LTL = 6 LE8A + 4 LE8TCNA + 4 LE8LRUA (LRU = third label-member family; local teacher r3 .4351 -> .4378).
# lx students QL_s96/s197 (192, --graph 1); RT42 = A PA x2 / B QL x2 + LX_s96 (single factor vs RT32 .66822). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
until grep -qx LRUA_DONE logs/queue_lab.out; do sleep 60; done
ls runs/LE8LRUA_s{96,197,300,400}.pt || { echo RT42_FAIL >> logs/queue_lab.out; exit 1; }
ln -sf /dev/shm/train_tchLTL.npy data/train_tchLTL.npy; ln -sf /dev/shm/valid_tchLTL.npy data/valid_tchLTL.npy
python teacher.py LTL LE8A_s96 LE8A_s197 LE8A_s300 LE8A_s400 LE8A_s500 LE8A_s600 LE8TCNA_s96 LE8TCNA_s197 LE8TCNA_s300 LE8TCNA_s400 LE8LRUA_s96 LE8LRUA_s197 LE8LRUA_s300 LE8LRUA_s400 > logs/teacher_LTL.log 2>&1
grep -q DONE logs/teacher_LTL.log || { echo RT42_FAIL >> logs/queue_lab.out; exit 1; }
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchLTL.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1"
python train.py --name QL_s96 $B --seed 96 > logs/QL_s96.log 2>&1 &
sleep 60
python train.py --name QL_s197 $B --seed 197 > logs/QL_s197.log 2>&1 &
wait
python make_csub6.py sub/RT42 --a runs/PA_s96_last.pt runs/PA_s197_last.pt --b runs/QL_s96_last.pt runs/QL_s197_last.pt runs/LX_s96_last.pt > logs/rt42_build.log 2>&1
ref311/bin/python check_submission.py sub/RT42 40 > logs/check_RT42_40.log 2>&1
cp sub/RT42.zip /workspace/submission_RT42_LRUteacherB.zip && echo RT42_DONE >> logs/queue_lab.out
