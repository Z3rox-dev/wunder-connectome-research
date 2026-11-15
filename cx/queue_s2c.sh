#!/bin/bash
# Support box 2: c1 likes smoothing -> combine longer slow context (sx 1024,8192) with extra c1 KD (--kdc1 2): VAlxLK1 s96/s197 vs VAlx and VAsxL per cluster.
# Never stops any machine; never submits.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
K="--addvalid v1 --vrep 3 --sx 1024,8192 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --kdc1 2"
python train.py --name VAlxLK1_s96 $K --seed 96 > logs/VAlxLK1_s96.log 2>&1 &
sleep 90; python train.py --name VAlxLK1_s197 $K --seed 197 > logs/VAlxLK1_s197.log 2>&1 &
wait
python eval_mix.py VAlxLK1_s96 VAlxLK1_s197 > logs/lk1_eval.log 2>&1
python plots/cluster_eval.py VAlx_s96 VAlxLK1_s96 > logs/lk1_cluster.log 2>&1; python plots/cluster_eval.py VAlx_s197 VAlxLK1_s197 >> logs/lk1_cluster.log 2>&1
echo S2C_DONE > logs/queue_s2c.out
