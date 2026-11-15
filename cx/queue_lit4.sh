#!/bin/bash
# Main box queue (2 concurrent train.py max, per coordination with the other session). Stage 2 (running): KDYc02_s96 + KDY_s197. Stage 3: SENC_s197 + KDYc2_s96. Stage 4: GMOM_s96. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1"
running() { ps -o args -C python | grep -q "train.py --name $1 "; }
while running KDYc02_s96 || running KDY_s197; do sleep 120; done
python eval_mix.py KDYc02_s96 KDY_s197 UT10_s96 UT10_s197 > logs/kdy2_eval.log 2>&1
python paired_boot.py UT10_s96 KDYc02_s96 > logs/kdy2_boot1.log 2>&1; python paired_boot.py UT10_s197 KDY_s197 > logs/kdy2_boot2.log 2>&1; echo KDY2_DONE >> logs/queue_lit2.out; echo KDY2_DONE
python train.py --name SENC_s197 $B --seed 197 --senc 128 > logs/SENC_s197.log 2>&1 &
sleep 120; python train.py --name KDYc2_s96 $B --seed 96 --kdyw 2.0 --kdws y > logs/KDYc2_s96.log 2>&1 &
wait
python eval_mix.py SENC_s197 KDYc2_s96 UT10_s96 UT10_s197 > logs/kdy3_eval.log 2>&1; python paired_boot.py UT10_s197 SENC_s197 > logs/kdy3_boot1.log 2>&1; python paired_boot.py UT10_s96 KDYc2_s96 > logs/kdy3_boot2.log 2>&1; echo KDY3_DONE
python train.py --name GMOM_s96 $B --seed 96 --gmom 0.99 > logs/GMOM_s96.log 2>&1
python eval_mix.py GMOM_s96 UT10_s96 > logs/gmom_eval.log 2>&1; python paired_boot.py UT10_s96 GMOM_s96 > logs/gmom_boot.log 2>&1; echo GMOM_DONE
