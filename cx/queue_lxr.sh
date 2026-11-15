#!/bin/bash
# production LRU student of the OLD teacher (tch12R2): LXR_s96 (lx recipe, lru-N96 d192 L2, all valid, graph compile 0) -> option RT47 = RT45 with
# the old-teacher B student as LRU (family x teacher diversity). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell lru-N96 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 0 --evals 2 --graph 1"
python train.py --name LXR_s96 $B --seed 96 > logs/LXR_s96.log 2>&1
[ -s runs/LXR_s96_last.pt ] || { echo LXR_FAIL >> logs/queue_lab.out; exit 1; }
python make_csub8.py sub/RT47 --a runs/PA_s96_last.pt runs/PA_s197_last.pt --b runs/QL_s96_last.pt runs/QLR_s96_last.pt runs/LXR_s96_last.pt > logs/rt47_build.log 2>&1 || { echo RT47_FAIL >> logs/queue_lab.out; exit 1; }
ref311/bin/python check_submission.py sub/RT47 40 > logs/check_RT47_40.log 2>&1
cp sub/RT47.zip /workspace/submission_RT47_LRUstudents_oldteacher.zip && echo RT47_DONE >> logs/queue_lab.out || echo RT47_FAIL >> logs/queue_lab.out
