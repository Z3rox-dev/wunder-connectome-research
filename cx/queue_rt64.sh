#!/bin/bash
# RT64 = RT52 with WIDE (256) students on the B side only (B rows are cheap on site; width 256 +.001 large tick, 10-28): A = PARF_s96/s197 (as RT52);
# B = QB256 s96/s197 + F with LTAR, LX_s96F (192, as RT52). Same model count as RT52 (2A + 3B); only 2 wide models to stay near RT52 site time (B rows ~40%, 256 = +40% kernel).
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
H="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H256 --layers 2 --hid 256 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1"
for j in "QB256_s96:QB256RF_s96:LTAR:sx" "QB256_s197:QB256RF_s197:LTAR:sx"; do IFS=: read src dst tch sx <<< "$j"
  X=""; [ "$sx" = sx ] && X="--sx 256,2048"; T=/dev/shm/train_tch$tch.npy
  python train.py --name $dst $H $X --teacher $T --init runs/${src}_last.pt --seed 7 > logs/$dst.log 2>&1
  [ -s runs/${dst}_last.pt ] || { echo RT64_FAIL >> logs/queue_lab.out; exit 1; }
done
python make_csub6.py sub/RT64 --a runs/PARF_s96_last.pt runs/PARF_s197_last.pt --b runs/QB256RF_s96_last.pt runs/QB256RF_s197_last.pt runs/LX_s96F_last.pt > logs/rt64_build.log 2>&1 || { echo RT64_FAIL >> logs/queue_lab.out; exit 1; }
ref311/bin/python check_submission.py sub/RT64 40 > logs/check_RT64_40.log 2>&1
cp sub/RT64.zip /workspace/submission_RT64_wideB256.zip && echo RT64_DONE >> logs/queue_lab.out || echo RT64_FAIL >> logs/queue_lab.out
