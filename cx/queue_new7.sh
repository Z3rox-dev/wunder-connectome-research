#!/bin/bash
# Support box after NEW6: SE96_s197 + SE96_s300 (shared encoder width 96 = MAC-neutral vs baseline), members for a cost-neutral U21. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q NEW6_DONE logs/queue_new6.out 2>/dev/null; do sleep 120; done
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --senc 96"
python train.py --name SE96_s197 $B --seed 197 > logs/SE96_s197.log 2>&1 &
sleep 120; python train.py --name SE96_s300 $B --seed 300 > logs/SE96_s300.log 2>&1 &
wait
echo NEW7_DONE
