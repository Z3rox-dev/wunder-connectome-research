#!/bin/bash
# FLOAT32 vs FLOAT16 training, same 2500-sequence train subset (+ V1 x3), RT2's large-set recipe; RAM ~53 GB per run (container OOM limit ~100 GB) -> runs one at a time.
# Judged on IDENTICAL float32 inputs (plots/f32_eval.py: V1 large, V2 per regime, holdout large). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in 96 197; do
  python train.py --name F32a_s$s --addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --unmix 1 --sside 48 --lr 0.001 --kd 30 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --wd 0.01 --hier 128 --dist 1.0 --mse 0.1 --compile 1 --evals 4 --nseq 2500 --f32 1 --seed $s > logs/F32a_s$s.log 2>&1
  python train.py --name F16a_s$s --addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --unmix 1 --sside 48 --lr 0.001 --kd 30 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --wd 0.01 --hier 128 --dist 1.0 --mse 0.1 --compile 1 --evals 4 --nseq 2500 --f32 0 --seed $s > logs/F16a_s$s.log 2>&1
done
python plots/f32_eval.py F16a_s96 F32a_s96 F16a_s197 F32a_s197 > logs/f32_eval.log 2>&1
echo F32_DONE >> logs/queue_f32.out
