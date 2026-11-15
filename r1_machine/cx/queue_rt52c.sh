#!/bin/bash
# RT52c = RT52 recipe on the INDEPENDENT seeds 500/600 (RT32b models): A PA_s300/s400 + F with E8AR (PARF); B QB_s300/s400 + F with LTAR (QBRF) + LX_s300 + F with tch12R2.
# Second final candidate at RT52 level; its site score also measures seed noise of an identical recipe. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
H="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1"
for j in "PA_s500:PARF_s500:E8AR:-" "PA_s600:PARF_s600:E8AR:-" "QB_s500:QBRF_s500:LTAR:sx" "QB_s600:QBRF_s600:LTAR:sx" "LX_s500:LXF_s500:tch12R2:sx"; do IFS=: read src dst tch sx <<< "$j"
  X=""; [ "$sx" = sx ] && X="--sx 256,2048"; T=/dev/shm/train_${tch#tch}; [ "$tch" = tch12R2 ] && T=/dev/shm/train_tch12R2.npy || T=/dev/shm/train_tch$tch.npy
  python train.py --name $dst $H $X --teacher $T --init runs/${src}_last.pt --seed 7 > logs/$dst.log 2>&1
  [ -s runs/${dst}_last.pt ] || { echo RT52C_FAIL >> logs/queue_lab.out; exit 1; }
done
python make_csub6.py sub/RT52c --a runs/PARF_s500_last.pt runs/PARF_s600_last.pt --b runs/QBRF_s500_last.pt runs/QBRF_s600_last.pt runs/LXF_s500_last.pt > logs/rt52b_build.log 2>&1 || { echo RT52C_FAIL >> logs/queue_lab.out; exit 1; }
ref311/bin/python check_submission.py sub/RT52c 40 > logs/check_RT52c_40.log 2>&1
cp sub/RT52c.zip /workspace/submission_RT52c_newseeds500_600.zip && echo RT52C_DONE >> logs/queue_lab.out || echo RT52C_FAIL >> logs/queue_lab.out
