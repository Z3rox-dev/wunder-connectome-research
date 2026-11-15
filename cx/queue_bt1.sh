#!/bin/bash
# Support box (after LXG_s300/s400): LARGE-TICK sweep #1 = longer truncated BPTT for quiet periods.
# VAlxC4k_s96 = VAlx recipe (train + V1 x3, sx 256,2048, kdreg) with --chunk 4000 (falls back to 2500 on OOM) -> judge V2 large tick vs VAlx_s96.
# Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "DONE best" logs/LXG_s300.log 2>/dev/null && grep -q "DONE best" logs/LXG_s400.log 2>/dev/null; do sleep 60; done
K="--addvalid v1 --vrep 3 --sx 256,2048 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 96"
python train.py --name VAlxC4k_s96 $K --chunk 4000 > logs/VAlxC4k_s96.log 2>&1
N=VAlxC4k_s96
if grep -q "OutOfMemory" logs/VAlxC4k_s96.log; then N=VAlxC25_s96; python train.py --name VAlxC25_s96 $K --chunk 2500 > logs/VAlxC25_s96.log 2>&1; fi
python eval_mix.py $N > logs/bt1_eval.log 2>&1; python plots/regime4_v2.py VAlx_s96 $N > logs/bt1_regime.log 2>&1
echo BT1_DONE > logs/queue_bt1.out
