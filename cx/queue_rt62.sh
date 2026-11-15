#!/bin/bash
# RT62 = RT52 recipe with NARROW students (width 160 = same quality as 192 at ~75% kernel cost) and one more student on the A side:
# A = PA160 s96/s197/s300 (teacher E8A) + F with E8AR; B = QB160 s96/s197 (LTA) + F with LTAR, LX160_s96 (tch12) + F with tch12R2.
# Cost ~4.5 model-units vs RT52 5; students 1->2->3->4 = .6930/.6932/.6935/.6937 (10-28). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
H="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H160 --layers 2 --hid 160 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1"
for j in "PA160_s96:PA160RF_s96:E8AR:-" "PA160_s197:PA160RF_s197:E8AR:-" "PA160_s300:PA160RF_s300:E8AR:-" "QB160_s96:QB160RF_s96:LTAR:sx" "QB160_s197:QB160RF_s197:LTAR:sx" "LX160_s96:LX160F_s96:12R2:sx"; do IFS=: read src dst tch sx <<< "$j"
  X=""; [ "$sx" = sx ] && X="--sx 256,2048"; T=/dev/shm/train_tch$tch.npy
  python train.py --name $dst $H $X --teacher $T --init runs/${src}_last.pt --seed 7 > logs/$dst.log 2>&1
  [ -s runs/${dst}_last.pt ] || { echo RT62_FAIL >> logs/queue_lab.out; exit 1; }
done
python make_csub6.py sub/RT62 --a runs/PA160RF_s96_last.pt runs/PA160RF_s197_last.pt runs/PA160RF_s300_last.pt --b runs/QB160RF_s96_last.pt runs/QB160RF_s197_last.pt runs/LX160F_s96_last.pt > logs/rt62_build.log 2>&1 || { echo RT62_FAIL >> logs/queue_lab.out; exit 1; }
ref311/bin/python check_submission.py sub/RT62 40 > logs/check_RT62_40.log 2>&1
cp sub/RT62.zip /workspace/submission_RT62_narrow160_3A3B.zip && echo RT62_DONE >> logs/queue_lab.out || echo RT62_FAIL >> logs/queue_lab.out
