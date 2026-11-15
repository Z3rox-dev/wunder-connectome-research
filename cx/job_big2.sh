#!/bin/bash
# 2026-11-07: rerun BIGB (384x3) and BIGC (512x2 odrop .1 12 ep) sequentially (first run OOM with 3 big jobs).
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --seed 300"
python train.py --name BIGC_s300 $B --cell mingru-H512 --hid 512 --layers 2 --lr 0.0005 --wd 0.05 --odrop 0.1 --epochs 12 > logs/BIGC_s300.log 2>&1; p1=0
python train.py --name BIGB_s300 $B --cell mingru-H384 --hid 384 --layers 3 --lr 0.0005 --wd 0.05 --epochs 8 > logs/BIGB_s300.log 2>&1; p2=0
true
for n in BIGB BIGC; do grep -q 'DONE best' logs/${n}_s300.log && echo BIG2_${n}_OK >> logs/queue_e8b.out || echo BIG2_FAIL_$n >> logs/queue_e8b.out; done
echo BIG2_DONE >> logs/queue_e8b.out
