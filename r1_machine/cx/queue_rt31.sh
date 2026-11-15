#!/bin/bash
# RT31 = RT29 with ONE change: B = 4 E8A students (PB_s96/s197/s300/s400) instead of PB x2 + RT2's LX x2 (old teacher). Same size/cost as RT29.
# Site question: does the old teacher in B help (diversity) or hurt (older period)? Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchE8A.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2"
for s in 300 400; do python train.py --name PB_s$s $B --seed $s > logs/PB_s$s.log 2>&1; done
python make_csub6.py sub/RT31 --a runs/PA_s96_last.pt runs/PA_s197_last.pt --b runs/PB_s96_last.pt runs/PB_s197_last.pt runs/PB_s300_last.pt runs/PB_s400_last.pt > logs/rt31_build.log 2>&1
ref311/bin/python check_submission.py sub/RT31 40 > logs/check_RT31_40.log 2>&1
cp sub/RT31.zip /workspace/submission_RT31_E8teacher_A2_B4allnew.zip; echo RT31_DONE >> logs/queue_lab.out
