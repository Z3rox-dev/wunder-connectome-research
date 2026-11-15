#!/bin/bash
# Support box after NEW4: NG_s96 (normalised decoupled-gate cell, spec mingru-H192-d1) + SENC_s400 (4th seed of the shared encoder, pair UT10_s400). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q NEW4_DONE logs/queue_new4.out 2>/dev/null; do sleep 120; done
B="--layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1"
python train.py --name NG_s96 --cell mingru-H192-d1 $B --seed 96 > logs/NG_s96.log 2>&1 &
sleep 120; python train.py --name SENC_s400 --cell mingru-H192 $B --seed 400 --senc 128 > logs/SENC_s400.log 2>&1 &
wait
echo NEW5_DONE
