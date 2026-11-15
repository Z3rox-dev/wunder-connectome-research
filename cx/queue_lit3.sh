#!/bin/bash
# Main box (replaces queue_lit2 after its stage-2 start). Runs KDY_s197 and SENC_s197 alongside KDYc02_s96 (3 concurrent, GPU guard), evaluates, then KDYc2_s96 + GMOM_s96. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1"
running() { ps -o args -C python | grep -q "train.py --name $1 "; }
freemb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
if ! running KDY_s197; then python train.py --name KDY_s197 $B --seed 197 --kdyw 0.5 --kdws y > logs/KDY_s197.log 2>&1 & sleep 150; fi
until [ "$(freemb)" -ge 9000 ]; do sleep 60; done
python train.py --name SENC_s197 $B --seed 197 --senc 128 > logs/SENC_s197.log 2>&1 &
sleep 60
while running KDYc02_s96 || running KDY_s197 || running SENC_s197; do sleep 120; done
python eval_mix.py KDYc02_s96 KDY_s197 SENC_s197 UT10_s96 UT10_s197 > logs/kdy2_eval.log 2>&1
python paired_boot.py UT10_s96 KDYc02_s96 > logs/kdy2_boot1.log 2>&1; python paired_boot.py UT10_s197 KDY_s197 SENC_s197 > logs/kdy2_boot2.log 2>&1; echo KDY2_DONE >> logs/queue_lit2.out; echo KDY2_DONE
python train.py --name KDYc2_s96 $B --seed 96 --kdyw 2.0 --kdws y > logs/KDYc2_s96.log 2>&1 &
sleep 120; python train.py --name GMOM_s96 $B --seed 96 --gmom 0.99 > logs/GMOM_s96.log 2>&1 &
wait
python eval_mix.py KDYc2_s96 GMOM_s96 UT10_s96 > logs/kdy3_eval.log 2>&1; python paired_boot.py UT10_s96 KDYc2_s96 GMOM_s96 > logs/kdy3_boot.log 2>&1; echo KDY3_DONE
