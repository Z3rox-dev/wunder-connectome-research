#!/bin/bash
# RT58 = RT52 with every F step redone at --maskfloor 0 (no weight on unscored valid rows). Clue: public repo (unscored u=.06 +.0045 vs uniform) + our in-period sweep (STETT->V1 FT, V2): floor .3/.1/.03/0 = .6905/.6911/.6915/.6918 (s96), .6889/.6894/.6898/.6902 (s197), small ticks +.0007..+.0014 monotone.
# Same models, same teachers (E8AR for PA, LTAR for QB, tch12R2 for LX), same inference cost as RT52. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
H="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1"
for j in "PA_s96:PARF0_s96:E8AR:-" "PA_s197:PARF0_s197:E8AR:-" "QB_s96:QBRF0_s96:LTAR:sx" "QB_s197:QBRF0_s197:LTAR:sx" "LX_s96:LXF0_s96:12R2:sx"; do IFS=: read src dst tch sx <<< "$j"
  X=""; [ "$sx" = sx ] && X="--sx 256,2048"; T=/dev/shm/train_tch$tch.npy
  python train.py --name $dst $H $X --teacher $T --init runs/${src}_last.pt --seed 7 > logs/$dst.log 2>&1
  [ -s runs/${dst}_last.pt ] || { echo RT58_FAIL >> logs/queue_lab.out; exit 1; }
done
python make_csub6.py sub/RT58 --a runs/PARF0_s96_last.pt runs/PARF0_s197_last.pt --b runs/QBRF0_s96_last.pt runs/QBRF0_s197_last.pt runs/LXF0_s96_last.pt > logs/rt58_build.log 2>&1 || { echo RT58_FAIL >> logs/queue_lab.out; exit 1; }
ref311/bin/python check_submission.py sub/RT58 40 > logs/check_RT58_40.log 2>&1
cp sub/RT58.zip /workspace/submission_RT58_RT52_Fmaskfloor0.zip && echo RT58_DONE >> logs/queue_lab.out || echo RT58_FAIL >> logs/queue_lab.out
