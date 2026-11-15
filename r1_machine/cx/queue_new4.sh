#!/bin/bash
# Support box after NEW3: SENC_s300 (3rd seed of the shared instrument encoder) + WCD_s96 (wall-clock decay in the minGRU candidate, spec -w1), U18 recipe. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q NEW3_DONE logs/queue_new3.out 2>/dev/null; do sleep 120; done
B="--layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1"
python train.py --name SENC_s300 --cell mingru-H192 $B --seed 300 --senc 128 > logs/SENC_s300.log 2>&1 &
sleep 120; python train.py --name WCD_s96 --cell mingru-H192-w1 $B --seed 96 > logs/WCD_s96.log 2>&1 &
wait
echo NEW4_DONE
