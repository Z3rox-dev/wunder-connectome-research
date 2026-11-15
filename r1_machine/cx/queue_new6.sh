#!/bin/bash
# Support box after NEW5: NG2_s96 (normalised cell with count readout + decay floor, spec mingru-H192-d2) + SE96_s96 (encoder width 96, pair UT10_s96). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q NEW5_DONE logs/queue_new5.out 2>/dev/null; do sleep 120; done
B="--layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1"
python train.py --name NG2_s96 --cell mingru-H192-d2 $B --seed 96 > logs/NG2_s96.log 2>&1 &
sleep 120; python train.py --name SE96_s96 --cell mingru-H192 $B --seed 96 --senc 96 > logs/SE96_s96.log 2>&1 &
wait
echo NEW6_DONE
