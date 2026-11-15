#!/bin/bash
# Main box after MG13H_DONE: cheaper hierarchical encoder (E1 48, E2 96) seeds 96/197, paired with UT10 and HIER(128) twins -> more timing margin. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q MG13H_DONE logs/queue_lit14.out 2>/dev/null; do sleep 120; done
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 96"
python train.py --name HIER96_s96 $B --seed 96 > logs/HIER96_s96.log 2>&1 &
sleep 120; python train.py --name HIER96_s197 $B --seed 197 > logs/HIER96_s197.log 2>&1 &
wait
python eval_mix.py HIER96_s96 HIER96_s197 HIER_s96 HIER_s197 UT10_s96 UT10_s197 > logs/hier96_eval.log 2>&1
python paired_boot.py UT10_s96 HIER96_s96 HIER_s96 > logs/hier96_boot1.log 2>&1; python paired_boot.py UT10_s197 HIER96_s197 HIER_s197 > logs/hier96_boot2.log 2>&1; echo HIER96_DONE
