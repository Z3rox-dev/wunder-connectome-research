#!/bin/bash
# RT42 retry: QL_s197 failed (graph capture invalidated by the producer thread's pin_memory; fixed in train.py). Retrain it, then build RT42.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchLTL.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1"
python train.py --name QL_s197 $B --seed 197 > logs/QL_s197.log 2>&1
[ -s runs/QL_s197_last.pt ] || { echo RT42_FAIL >> logs/queue_lab.out; exit 1; }
python make_csub6.py sub/RT42 --a runs/PA_s96_last.pt runs/PA_s197_last.pt --b runs/QL_s96_last.pt runs/QL_s197_last.pt runs/LX_s96_last.pt > logs/rt42_build.log 2>&1 || { echo RT42_FAIL >> logs/queue_lab.out; exit 1; }
ref311/bin/python check_submission.py sub/RT42 40 > logs/check_RT42_40.log 2>&1
cp sub/RT42.zip /workspace/submission_RT42_LRUteacherB.zip && echo RT42_DONE >> logs/queue_lab.out || echo RT42_FAIL >> logs/queue_lab.out
