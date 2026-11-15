#!/bin/bash
# SURGICAL fine-tuning test (Lee et al. ICLR 2023): train-only students STETT fine-tuned on V1 (F-step recipe, KD from train-only teacher ETT) with only the INPUT layers (SFI) or only the HEAD (SFH) trainable; compare with full fine-tune WFT (main) on V2.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
H="--validonly true --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --fast 1 --graph 1 --sx 256,2048 --teacher /dev/shm/train_tchETT.npy"
for s in 96 197; do
  python train.py --name SFI_s$s $H --trainp sside,hier_lin,sx_proj,rnn.inp --init runs/STETT_s${s}_last.pt --seed 7 > logs/SFI_s$s.log 2>&1 || { echo SFT_FAIL >> logs/queue_lab.out; exit 1; }
  python train.py --name SFH_s$s $H --trainp head --init runs/STETT_s${s}_last.pt --seed 7 > logs/SFH_s$s.log 2>&1 || { echo SFT_FAIL >> logs/queue_lab.out; exit 1; }
done
echo SFT_DONE >> logs/queue_lab.out
