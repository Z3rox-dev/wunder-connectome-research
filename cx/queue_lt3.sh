#!/bin/bash
# Large-tick gen-2 teacher from 3-layer window proxies (L3_s300/s400/s500, trained train + V1): large-tick train rows = .5 tch12 + .5 mean(L3);
# then L3 students (HPW1k recipe + 3 layers) with that teacher at seeds 96/600/700 (not the teacher seeds). Judge V2 r3 vs L3 same seed. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -e /dev/shm/train_tch12.npy ] || ln -s /workspace/cx/data/train_tch12.npy /dev/shm/train_tch12.npy
python teacher_lg.py LT3 data/valid_tch12.npy L3_s300 L3_s400 L3_s500 > logs/teacher_lt3.log 2>&1
./queue_winx.sh L3T:96:--layers+3,L3T:600:--layers+3,L3T:700:--layers+3 /dev/shm/train_tchLT3.npy
echo LT3_DONE > logs/queue_lt3.out
