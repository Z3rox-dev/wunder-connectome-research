#!/bin/bash
# Main box (2-job policy): side-shared book encoder SSIDE (one encoder for i0 bid, i0 ask, i1 bid, i1 ask, E=64, per-side scale+bias) seeds 96/197, paired with UT10 and SENC twins. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 64"
njobs() { ps -o args -C python | grep -c "train.py --name"; }
until [ "$(njobs)" -lt 2 ]; do sleep 120; done
python train.py --name SSIDE_s96 $B --seed 96 > logs/SSIDE_s96.log 2>&1 &
sleep 300
until [ "$(njobs)" -lt 2 ]; do sleep 120; done
python train.py --name SSIDE_s197 $B --seed 197 > logs/SSIDE_s197.log 2>&1 &
wait
while ps -o args -C python | grep -q "train.py --name SSIDE_s"; do sleep 120; done
python eval_mix.py SSIDE_s96 SSIDE_s197 SENC_s96 SENC_s197 UT10_s96 UT10_s197 > logs/sside_eval.log 2>&1
python paired_boot.py UT10_s96 SSIDE_s96 SENC_s96 > logs/sside_boot1.log 2>&1; python paired_boot.py UT10_s197 SSIDE_s197 SENC_s197 > logs/sside_boot2.log 2>&1; echo SSIDE_DONE
