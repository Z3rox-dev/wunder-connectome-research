#!/bin/bash
# Main box: (1) 4 averaged categorical heads (--mh 4), (2) deeper student 3x160, both U18 recipe (teacher10, unmix), seed 96 paired with UT10_s96. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --seed 96"
python train.py --name MH4_s96 --cell mingru-H192 --layers 2 --hid 192 --mh 4 $B > logs/MH4_s96.log 2>&1 &
sleep 120; python train.py --name UT10d_d160L3_s96 --cell mingru-H160 --layers 3 --hid 160 $B > logs/UT10d_d160L3_s96.log 2>&1 &
wait
python eval_mix.py MH4_s96 UT10d_d160L3_s96 UT10_s96 > logs/mh_eval.log 2>&1; python paired_boot.py UT10_s96 MH4_s96 UT10d_d160L3_s96 > logs/mh_boot.log 2>&1; echo MH_DONE
