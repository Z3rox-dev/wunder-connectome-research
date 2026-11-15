#!/bin/bash
# LEAN-vs-FULL pipeline ablation under the pseudo-future judge (train-only -> ALL valid): how much of our .6932 comes from each big stage?
# Stage A (single plain label model, no KD, 14 ep, AdamW) | B (+ early stop 8 ep = LE8T) | C (+ KD students of ETT = STETT) | existing refs. Here: plain 14-ep label members with the public-repo style (GRU-like, no unmix/sside/hier, mask-weight floor .06), seeds 96/197.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
for s in 96 197; do
python train.py --name LEANP_s$s --addvalid v1 --vrep 0 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --maskfloor 0.06 --teacher data/train_tch10.npy --kd 0 --unmix 0 --lr 0.001 --dist 1.0 --evals 4 --nseq 0 --fast 1 --compile 1 --graph 1 --seed $s > logs/LEANP_s$s.log 2>&1 &
sleep 60
done; wait
python eval_mix.py LEANP_s96 LEANP_s197 > /dev/null 2>&1
python plots/allvalid_ens.py LEANP_s96+LEANP_s197 LEANP_s96 LEANP_s197 LE8T_s300+LE8T_s400 STETT_s96+STETT_s197 > logs/lean.log 2>&1
echo LEAN_DONE >> logs/queue_lab.out
