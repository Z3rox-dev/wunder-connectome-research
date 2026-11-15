#!/bin/bash
# Main box, while RT2b waits for the support box: proxy test of a LARGE-TICK gen-2 teacher for the B set.
# VAlxG = VAlx recipe (train + V1 x3, sx 256,2048, kdreg) but train rows of large-tick seqs distilled from .5 teacher12 + .5 VAlx_s96/s197 -> judge V2 large tick vs VAlx same seed. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "DONE best" logs/LX_s700.log 2>/dev/null && grep -q "DONE best" logs/LX_s800.log 2>/dev/null; do sleep 60; done
python teacher_lg.py LG VAlx_s96_last VAlx_s197_last > logs/teacher_lg.log 2>&1
H="--addvalid v1 --vrep 3 --sx 256,2048 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchLG.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name VAlxG_s96 $H --seed 96 > logs/VAlxG_s96.log 2>&1 &
sleep 120; python train.py --name VAlxG_s197 $H --seed 197 > logs/VAlxG_s197.log 2>&1 &
wait
python eval_mix.py VAlxG_s96 VAlxG_s197 > logs/lg_eval.log 2>&1
python plots/regime_v2.py VAlx_s96 VAlxG_s96 > logs/lg_regime.log 2>&1; python plots/regime_v2.py VAlx_s197 VAlxG_s197 >> logs/lg_regime.log 2>&1
echo LG_DONE > logs/queue_lg.out
