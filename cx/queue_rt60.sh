#!/bin/bash
# RT60 = RT52 with every F step redone WITHOUT mask weights (uniform over all valid rows): a site test of the hidden-test-mask hypothesis.
# RT58 (F focused on the valid mask, floor 0) expected +.0006, site -.00005; no-mask production members: valid mask r0..r2 -.001..-.003, unscored rows +.002.
# If the test mask differs from the valid one RT60 >= RT52 on site; if not, ~-.001. Same models/teachers/cost as RT52. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
H="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1"
for j in "PA_s96:PARFU_s96:E8AR:-" "PA_s197:PARFU_s197:E8AR:-" "QB_s96:QBRFU_s96:LTAR:sx" "QB_s197:QBRFU_s197:LTAR:sx" "LX_s96:LXFU_s96:12R2:sx"; do IFS=: read src dst tch sx <<< "$j"
  X=""; [ "$sx" = sx ] && X="--sx 256,2048"; T=/dev/shm/train_tch$tch.npy
  python train.py --name $dst $H $X --teacher $T --init runs/${src}_last.pt --seed 7 > logs/$dst.log 2>&1
  [ -s runs/${dst}_last.pt ] || { echo RT60_FAIL >> logs/queue_lab.out; exit 1; }
done
python make_csub6.py sub/RT60 --a runs/PARFU_s96_last.pt runs/PARFU_s197_last.pt --b runs/QBRFU_s96_last.pt runs/QBRFU_s197_last.pt runs/LXFU_s96_last.pt > logs/rt60_build.log 2>&1 || { echo RT60_FAIL >> logs/queue_lab.out; exit 1; }
ref311/bin/python check_submission.py sub/RT60 40 > logs/check_RT60_40.log 2>&1
cp sub/RT60.zip /workspace/submission_RT60_RT52_Funiform_masktest.zip && echo RT60_DONE >> logs/queue_lab.out || echo RT60_FAIL >> logs/queue_lab.out
