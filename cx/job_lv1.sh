#!/bin/bash
# ESTIMATION-WINDOW DIVERSITY (Pesaran & Pick 2011; Clark & McCracken 2009: combining forecasts from different estimation windows is robust under breaks):
# label members trained ONLY on the recent window V1 (936 seqs, kd 0, LE8F recipe), 10 and 25 epochs (last ckpt), to be mixed into the E6 teacher on V2.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
until grep -qx -E "LX_DONE_LE8M1|LX_FAIL_LE8M1" logs/queue_lab.out; do sleep 30; done
K="--validonly true --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher /dev/shm/train_tchETT.npy --kd 0 --unmix 1 --sside 48 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --fast 1 --graph 1 --lr 0.001 --evals 5"
python train.py --name LV1E10_s96 $K --epochs 10 --seed 96 > logs/LV1E10_s96.log 2>&1 & sleep 60
python train.py --name LV1E25_s96 $K --epochs 25 --seed 96 > logs/LV1E25_s96.log 2>&1 & wait
for n in LV1E10_s96 LV1E25_s96; do [ -f runs/${n}_last.pt ] || { echo LV1_FAIL >> logs/queue_lab.out; exit 1; }; done
echo LV1_DONE >> logs/queue_lab.out
