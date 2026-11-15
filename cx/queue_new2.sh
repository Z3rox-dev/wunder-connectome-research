#!/bin/bash
# Support box: QAGE_s96 (per-column staleness features) and SENC_s96 (shared instrument encoder 128), U18 recipe, paired with UT10_s96 (eval on main). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --seed 96"
python train.py --name QAGE_s96 $B --qage 1 > logs/QAGE_s96.log 2>&1 &
sleep 120; python train.py --name SENC_s96 $B --senc 128 > logs/SENC_s96.log 2>&1 &
wait
echo NEW2_DONE
