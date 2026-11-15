#!/bin/bash
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
H="--validonly true --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --fast 1 --graph 1 --sx 256,2048 --teacher /dev/shm/train_tchETT.npy"
for f in 0.1 0.3 1.0; do for s in 96 197; do
  python train.py --name KM${f/./}_s$s $H --kdmf $f --init runs/STETT_s${s}_last.pt --seed 7 > logs/KM${f/./}_s$s.log 2>&1 || { echo KDMF_FAIL >> logs/queue_lab.out; exit 1; }
done; done
python eval_mix.py KM01_s96 KM01_s197 KM03_s96 KM03_s197 KM10_s96 KM10_s197 > /dev/null 2>&1
python plots/v2abs.py FF0_s96 FF0_s197 KM01_s96 KM01_s197 KM03_s96 KM03_s197 KM10_s96 KM10_s197 > logs/kdmf.log 2>&1
echo KDMF_DONE >> logs/queue_lab.out
