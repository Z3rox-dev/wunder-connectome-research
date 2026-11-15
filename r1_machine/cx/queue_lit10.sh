#!/bin/bash
# Main box after SS2_DONE: SIAM_s96 + SIAM_s197 (siamese first minGRU stage shared by i0/i1, width 128, then 1 main layer 192), paired with UT10 / SENC twins. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q SS2_DONE logs/queue_lit9.out 2>/dev/null; do sleep 120; done
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --siam 128"
python train.py --name SIAM_s96 $B --seed 96 > logs/SIAM_s96.log 2>&1 &
sleep 120; python train.py --name SIAM_s197 $B --seed 197 > logs/SIAM_s197.log 2>&1 &
wait
python eval_mix.py SIAM_s96 SIAM_s197 SENC_s96 SENC_s197 UT10_s96 UT10_s197 > logs/siam_eval.log 2>&1
python paired_boot.py UT10_s96 SIAM_s96 SENC_s96 > logs/siam_boot1.log 2>&1; python paired_boot.py UT10_s197 SIAM_s197 SENC_s197 > logs/siam_boot2.log 2>&1; echo SIAM_DONE
