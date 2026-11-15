#!/bin/bash
# LOCAL PROXY of the BV3F 'valid fine-tune' on the new-teacher small-tick students: STE8 (kr, teacher E8) + 3 ep on V1 ONLY (true mask), lr 2e-4,
# KD from E8 -> STE8F_s96/s197, judged on V2 (never seen) vs STE8 .6919/.6916 (pair .6922). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H="--validonly true --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher /dev/shm/train_tchE8.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 2"
for s in 96 197; do python train.py --name STE8F_s$s $H --init runs/STE8_s${s}_last.pt --seed $s > logs/STE8F_s$s.log 2>&1; done
python eval_mix.py STE8F_s96 STE8F_s197 > logs/ft_eval.log 2>&1; python plots/v2abs.py STE8F_s96 STE8F_s197 STE8_s96 STE8_s197 > logs/ft_v2.log 2>&1
python plots/v2ens.py STE8F_s96+STE8F_s197 STE8_s96+STE8_s197 >> logs/ft_v2.log 2>&1
echo FT_DONE >> logs/queue_lab.out
