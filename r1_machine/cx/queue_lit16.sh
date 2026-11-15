#!/bin/bash
# Main box after HIER96_DONE: does weight sharing move the optimal training length? HIER_e20_s96 / HIER_e20_s197 (20 epochs instead of 14; earlier non-shared models got worse with longer training). Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q HIER96_DONE logs/queue_lit15.out 2>/dev/null; do sleep 120; done
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 20 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name HIER_e20_s96 $B --seed 96 > logs/HIER_e20_s96.log 2>&1 &
sleep 120; python train.py --name HIER_e20_s197 $B --seed 197 > logs/HIER_e20_s197.log 2>&1 &
wait
python eval_mix.py HIER_e20_s96 HIER_e20_s197 HIER_s96 HIER_s197 > logs/hiere20_eval.log 2>&1
python paired_boot.py HIER_s96 HIER_e20_s96 > logs/hiere20_boot1.log 2>&1; python paired_boot.py HIER_s197 HIER_e20_s197 > logs/hiere20_boot2.log 2>&1; echo HIERE20_DONE
