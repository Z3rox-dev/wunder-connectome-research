#!/bin/bash
# Support box 3: 3rd seed of the c1 extra-KD test: VAlxK1_s300 (--kdc1 2); baseline VAlx_s300 trains on support-4. Never stops any machine; never submits.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
K="--addvalid v1 --vrep 3 --sx 256,2048 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 300"
python train.py --name VAlxK1_s300 $K --kdc1 2 > logs/VAlxK1_s300.log 2>&1
python eval_mix.py VAlxK1_s300 > logs/k1c_eval.log 2>&1
echo S3D_DONE > logs/queue_s3d.out
