#!/bin/bash
# Main box (3rd slot): MARKET AUGMENTATION test, large set. VAlxJ_s96 = VAlx recipe + --jit 0.2 (per-sequence log-normal scale per feature group, training only) vs VAlx_s96.
# Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
K="--addvalid v1 --vrep 3 --sx 256,2048 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 96"
python train.py --name VAlxJ_s96 $K --jit 0.2 > logs/VAlxJ_s96.log 2>&1
python eval_mix.py VAlxJ_s96 > logs/jit_eval.log 2>&1; python plots/regime4_v2.py VAlx_s96 VAlxJ_s96 > logs/jit_regime.log 2>&1
echo JIT_DONE > logs/queue_jit.out
