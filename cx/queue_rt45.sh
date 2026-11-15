#!/bin/bash
# RT45 = RT42 with B student-family diversity: B = QL_s96 (minGRU) + QLR_s96 (LRU student lru-N96 d192 L2, ~same kernel cost) + LX_s96 (old teacher);
# A = PA x2. Teacher LTL (RT42's). mgu16l kernel via make_csub8.py. Local analog: 2 minGRU + 1 LRU students r3 .4391 vs 2 minGRU .4382.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
until grep -qx LTL2_DONE logs/queue_lab.out || grep -qx LTL2_FAIL logs/queue_lab.out; do sleep 30; done
grep -qx LTL2_DONE logs/queue_lab.out || { echo RT45_FAIL >> logs/queue_lab.out; exit 1; }
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell lru-N96 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchLTL.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 0 --evals 2 --graph 1"
python train.py --name QLR_s96 $B --seed 96 > logs/QLR_s96.log 2>&1
[ -s runs/QLR_s96_last.pt ] || { echo RT45_FAIL >> logs/queue_lab.out; exit 1; }
python make_csub8.py sub/RT45 --a runs/PA_s96_last.pt runs/PA_s197_last.pt --b runs/QL_s96_last.pt runs/QLR_s96_last.pt runs/LX_s96_last.pt > logs/rt45_build.log 2>&1 || { echo RT45_FAIL >> logs/queue_lab.out; exit 1; }
ref311/bin/python check_submission.py sub/RT45 40 > logs/check_RT45_40.log 2>&1
cp sub/RT45.zip /workspace/submission_RT45_LRUstudentB.zip && echo RT45_DONE >> logs/queue_lab.out || echo RT45_FAIL >> logs/queue_lab.out
