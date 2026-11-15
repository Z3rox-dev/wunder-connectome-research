#!/bin/bash
# Main box after HIER2_DONE: big hierarchical-encoder models (3x256, teacher10 KD) = teacher13 members. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q HIER2_DONE logs/queue_lit13.out 2>/dev/null; do sleep 120; done
B="--cell mingru-H256 --layers 3 --hid 256 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name MG13h_d256L3 $B --seed 205 > logs/MG13h_d256L3.log 2>&1 &
sleep 120; python train.py --name MG13h_d256L3_s2 $B --seed 206 > logs/MG13h_d256L3_s2.log 2>&1 &
wait
python eval_mix.py MG13h_d256L3 MG13h_d256L3_s2 MG12s_d256L3 MG12s_d256L3_s2 > logs/mg13h_eval.log 2>&1; echo MG13H_DONE
