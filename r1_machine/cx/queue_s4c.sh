#!/bin/bash
# Support box 4: second seed of the c1 KD x4 test (VAlxK1x4_s197, --kdc1 4) + eval of VAlx_s300 when it ends (baseline for VAlxK1_s300 on support-3).
# Never stops any machine; never submits.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
K="--addvalid v1 --vrep 3 --sx 256,2048 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name VAlxK1x4_s197 $K --kdc1 4 --seed 197 > logs/VAlxK1x4_s197.log 2>&1
until grep -q "DONE best" logs/VAlx_s300.log 2>/dev/null; do sleep 60; done
python eval_mix.py VAlx_s300 VAlxK1x4_s197 > logs/s4c_eval.log 2>&1
echo S4C_DONE > logs/queue_s4c.out
