#!/bin/bash
# Low-rank decoded trade features: --plr 4 (trades only) and --plr 3 (prices i0+i1 + trades), U18 recipe, seed 96 paired with UT10_s96. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --seed 96"
python train.py --name PL4_s96 $B --plr 4 > logs/PL4_s96.log 2>&1 &
sleep 120; python train.py --name PL3_s96 $B --plr 3 > logs/PL3_s96.log 2>&1 &
wait
python eval_mix.py PL4_s96 PL3_s96 UT10_s96 > logs/ptr_eval.log 2>&1; python paired_boot.py UT10_s96 PL4_s96 PL3_s96 > logs/ptr_boot.log 2>&1; echo PTR_DONE
