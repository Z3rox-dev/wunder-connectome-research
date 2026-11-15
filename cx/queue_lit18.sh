#!/bin/bash
# Main box after QW_DONE: T12H_s300 + T12H_s400 (HIER students of teacher12; teacher files in /dev/shm because the main disk is full) -> members for a 3-model U23. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q QW_DONE logs/queue_lit17.out 2>/dev/null; do sleep 120; done
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name T12H_s300 $B --seed 300 > logs/T12H_s300.log 2>&1 &
sleep 120; python train.py --name T12H_s400 $B --seed 400 > logs/T12H_s400.log 2>&1 &
wait
python eval_mix.py T12H_s300 T12H_s400 UT10_s300 UT10_s400 HIER_s300 HIER_s400 > logs/t12h2_eval.log 2>&1
python paired_boot.py UT10_s300 T12H_s300 HIER_s300 > logs/t12h2_boot1.log 2>&1; python paired_boot.py UT10_s400 T12H_s400 HIER_s400 > logs/t12h2_boot2.log 2>&1; echo T12H2_DONE
