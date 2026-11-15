#!/bin/bash
# RT54 = RT52 with the B side from the LRU teacher (RT42's QL students), fine-tuned like RT52 (F: 3 ep on all valid, lr 2e-4, cross-fitted valid targets LTAR).
# Rationale: RT45 (LRU teacher + LRU student) -.0003 on site, while the LRU student alone costs ~-.0011 locally outside c1 -> the LRU teacher may be worth ~+.0008.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fail() { echo RT54_FAIL >> logs/queue_lab.out; exit 1; }
H="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1 --sx 256,2048"
for s in 96 197; do python train.py --name QLRF_s$s $H --teacher /dev/shm/train_tchLTAR.npy --init runs/QL_s${s}_last.pt --seed 7 > logs/QLRF_s$s.log 2>&1 || fail; done
python make_csub6.py sub/RT54 --a runs/PARF_s96_last.pt runs/PARF_s197_last.pt --b runs/QLRF_s96_last.pt runs/QLRF_s197_last.pt runs/LX_s96F_last.pt > logs/rt54_build.log 2>&1 || fail
ref311/bin/python check_submission.py sub/RT54 40 > logs/check_RT54_40.log 2>&1 || fail
cp sub/RT54.zip /workspace/submission_RT54_recencyXfit_LRUteacherB.zip && echo RT54_DONE >> logs/queue_lab.out || fail
