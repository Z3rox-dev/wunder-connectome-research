#!/bin/bash
# Main box: narrow-encoder replicas T12HN_s197 / T12HN_s400 (sside 32, hier 96; s96 gave valid +0.0006 holdout -0.0004; faster -> room for a 4th member). Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q LIT25_DONE logs/queue_lit25.out 2>/dev/null; do sleep 60; done
H="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 32 --hier 96"
python train.py --name T12HN_s197 $H --teacher /dev/shm/train_tch12.npy --seed 197 > logs/T12HN_s197.log 2>&1 &
sleep 120; python train.py --name T12HN_s400 $H --teacher /dev/shm/train_tch12.npy --seed 400 > logs/T12HN_s400.log 2>&1 &
wait
python eval_mix.py T12HN_s197 T12HN_s400 T12H_s197 T12H_s400 > logs/lit26_eval.log 2>&1
python paired_boot.py T12H_s197 T12HN_s197 > logs/lit26_boot1.log 2>&1; python paired_boot.py T12H_s400 T12HN_s400 > logs/lit26_boot2.log 2>&1; echo LIT26_DONE
