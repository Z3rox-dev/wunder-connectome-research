#!/bin/bash
# RT48 = RT32 with A students from the LRU A teacher E8AL (6 LE8A + 4 LE8LRUA) at width 192 (single factor; local A chain: small ticks +.0003..+.0010).
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
A="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchE8AL.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1"
python train.py --name PAL_s96 $A --seed 96 > logs/PAL_s96.log 2>&1 &
sleep 60
python train.py --name PAL_s197 $A --seed 197 > logs/PAL_s197.log 2>&1 &
wait
[ -s runs/PAL_s96_last.pt ] && [ -s runs/PAL_s197_last.pt ] || { echo RT48_FAIL >> logs/queue_lab.out; exit 1; }
python make_csub6.py sub/RT48 --a runs/PAL_s96_last.pt runs/PAL_s197_last.pt --b runs/QB_s96_last.pt runs/QB_s197_last.pt runs/LX_s96_last.pt > logs/rt48_build.log 2>&1 || { echo RT48_FAIL >> logs/queue_lab.out; exit 1; }
ref311/bin/python check_submission.py sub/RT48 40 > logs/check_RT48_40.log 2>&1
cp sub/RT48.zip /workspace/submission_RT48_LRUteacherA.zip && echo RT48_DONE >> logs/queue_lab.out || echo RT48_FAIL >> logs/queue_lab.out
