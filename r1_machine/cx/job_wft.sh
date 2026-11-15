#!/bin/bash
# WiSE-FT test (literature: Wortsman et al. 2022): train-only students STETT -> fine-tune on V1 (KD from train-only teacher ETT, F-step recipe) -> weight interpolation alpha 0..1, judged on V2.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
H="--validonly true --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --fast 1 --graph 1 --sx 256,2048 --teacher /dev/shm/train_tchETT.npy"
for s in 96 197; do python train.py --name WFT_s$s $H --init runs/STETT_s${s}_last.pt --seed 7 > logs/WFT_s$s.log 2>&1 || { echo WFT_FAIL >> logs/queue_lab.out; exit 1; }; done
for s in 96 197; do python plots/wise_interp.py STETT_s${s}_last WFT_s${s}_last WI_s$s 0.25,0.5,0.75,1; done
N=""; for s in 96 197; do for a in 25 50 75 100; do N="$N WI_s${s}_a$a"; done; done
python eval_mix.py $N > /dev/null 2>&1
{ python plots/v2abs.py STETT_s96 STETT_s197 $N; python plots/r3_cluster.py STETT_s96 STETT_s197 $N; } > logs/wft.log 2>&1
echo WFT_DONE >> logs/queue_lab.out
