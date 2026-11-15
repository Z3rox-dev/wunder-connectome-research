#!/bin/bash
# MASK-FT OF LABEL MEMBERS (public repo: valid FT with the TRUE mask, unscored weight u, = +.0045 per model, biggest lever there). In-period judge V2:
# train-only members LE8T_s300/s400 -> fine-tune on V1 only (validonly true), kd 0 (labels), 3 ep lr 2e-4, floor f in {0, .06} -> MFT*_s; compare with LE8T (train-only) and LE8F_s300/s400 (train + V1 x3 in training, 8 ep).
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
H="--validonly true --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 0 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --fast 1 --graph 1 --teacher data/train_tch10.npy"
for f in 0 0.06; do for s in 300 400; do
  python train.py --name MFT${f/./}_s$s $H --maskfloor $f --init runs/LE8T_s${s}.pt --seed 7 > logs/MFT${f/./}_s$s.log 2>&1 || { echo MFT_FAIL >> logs/queue_lab.out; exit 1; }
done; done
python eval_mix.py MFT0_s300 MFT0_s400 MFT006_s300 MFT006_s400 LE8T_s300 LE8T_s400 LE8F_s300 LE8F_s400 > /dev/null 2>&1
python plots/v2abs.py LE8T_s300 LE8T_s400 MFT0_s300 MFT0_s400 MFT006_s300 MFT006_s400 LE8F_s300 LE8F_s400 > logs/mft.log 2>&1
python plots/r3_cluster.py LE8T_s300 LE8T_s400 MFT0_s300 MFT0_s400 MFT006_s300 MFT006_s400 LE8F_s300 LE8F_s400 >> logs/mft.log 2>&1
echo MFT_DONE >> logs/queue_lab.out
