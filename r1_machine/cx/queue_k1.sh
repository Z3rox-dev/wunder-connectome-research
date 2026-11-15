#!/bin/bash
# Main box (after queue_ss/queue_dc s96): extra KD for the hard large-tick sub-market c1 (c1 gains most from smoothing: sx + strong KD).
# VAlxK1 = VAlx recipe + --kdc1 2 (KD x2 on c1 sequences only), seeds 96/197; VAlxK1x4_s96 = --kdc1 4. Judge V2 large tick per cluster vs VAlx.
# Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q SS_DONE logs/queue_ss_s96.out 2>/dev/null && grep -q DC_DONE logs/queue_dc_s96.out 2>/dev/null; do sleep 60; done
K="--addvalid v1 --vrep 3 --sx 256,2048 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name VAlxK1_s96 $K --kdc1 2 --seed 96 > logs/VAlxK1_s96.log 2>&1 &
sleep 90; python train.py --name VAlxK1_s197 $K --kdc1 2 --seed 197 > logs/VAlxK1_s197.log 2>&1 &
sleep 90; python train.py --name VAlxK1x4_s96 $K --kdc1 4 --seed 96 > logs/VAlxK1x4_s96.log 2>&1 &
wait
python eval_mix.py VAlxK1_s96 VAlxK1_s197 VAlxK1x4_s96 > logs/k1_eval.log 2>&1
python plots/cluster_eval.py VAlx_s96 VAlxK1_s96 VAlxK1x4_s96 > logs/k1_cluster.log 2>&1; python plots/cluster_eval.py VAlx_s197 VAlxK1_s197 >> logs/k1_cluster.log 2>&1
echo K1_DONE > logs/queue_k1.out
