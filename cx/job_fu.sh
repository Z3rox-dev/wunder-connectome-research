#!/bin/bash
# In-period judge of the RT60 idea: STETT -> F step on V1 with uniform weights (FU) vs floor .1 (FF01 = RT52-type) vs floor 0 (FF0 = RT58-type)
# vs KD uniform + labels floor 0 (KM10); each scored on V2 under test-mask mixtures m + f(1-m) (plots/mask_mix_gap.py v2). Marker FU_DONE/FU_FAIL.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
H="--validonly true --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --fast 1 --graph 1 --sx 256,2048 --teacher /dev/shm/train_tchETT.npy"
for s in 96 197; do
  python train.py --name FU_s$s $H --init runs/STETT_s${s}_last.pt --seed 7 > logs/FU_s$s.log 2>&1 || { echo FU_FAIL >> logs/queue_lab.out; exit 1; }
  python train.py --name FF01_s$s $H --maskw data/train_pm.npy --maskfloor 0.1 --init runs/STETT_s${s}_last.pt --seed 7 > logs/FF01_s$s.log 2>&1 || { echo FU_FAIL >> logs/queue_lab.out; exit 1; }
done
python eval_mix.py FU_s96 FU_s197 FF01_s96 FF01_s197 FF0_s96 FF0_s197 KM10_s96 KM10_s197 > logs/fu_evalmix.log 2>&1
for n in FU FF01 FF0 KM10; do echo "== $n"; python plots/mask_mix_gap.py /dev/shm/q_${n}_s96.npz,/dev/shm/q_${n}_s197.npz v2; done > logs/fu_maskmix.log 2>&1
echo FU_DONE >> logs/queue_lab.out
