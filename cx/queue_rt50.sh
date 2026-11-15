#!/bin/bash
# RT50 = RT32 with every student given the site-proven BV3F step (10-19: +.0004): 3 epochs on ALL valid only, lr 2e-4, KD from its own teacher, init = student.
# PA_s96/s197 (E8A), QB_s96/s197 (LTA), LX_s96 (tch12R2). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
H="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1"
for j in "PA_s96 E8A -" "PA_s197 E8A -" "QB_s96 LTA sx" "QB_s197 LTA sx" "LX_s96 tch12R2 sx"; do set -- $j
  X=""; [ "$3" = sx ] && X="--sx 256,2048"
  python train.py --name ${1}F $H $X --teacher /dev/shm/train_tch$2.npy --init runs/${1}_last.pt --seed 7 > logs/${1}F.log 2>&1
  [ -s runs/${1}F_last.pt ] || { echo RT50_FAIL >> logs/queue_lab.out; exit 1; }
done
python make_csub6.py sub/RT50 --a runs/PA_s96F_last.pt runs/PA_s197F_last.pt --b runs/QB_s96F_last.pt runs/QB_s197F_last.pt runs/LX_s96F_last.pt > logs/rt50_build.log 2>&1 || { echo RT50_FAIL >> logs/queue_lab.out; exit 1; }
ref311/bin/python check_submission.py sub/RT50 40 > logs/check_RT50_40.log 2>&1
cp sub/RT50.zip /workspace/submission_RT50_RT32_validfinetune.zip && echo RT50_DONE >> logs/queue_lab.out || echo RT50_FAIL >> logs/queue_lab.out
