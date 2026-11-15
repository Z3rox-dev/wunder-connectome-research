#!/bin/bash
# Master pipeline after the session-end kill (launch with setsid so it survives). Never stops the machine.
# Lanes: (A) resume TCN-384 student, (B) site GRUs 320 and 2x192, (C) official check of A4 (CPU), (D) teacher6 + next students.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 20; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 40; done; }
T5="--maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0"
( ref311/bin/python check_submission.py sub/A4_gru256 1873 > logs/check_A4_full.log 2>&1 ) &
( python train.py --name G5_tcn384r --init runs/G5_tcn384_last.pt --cell tcn --layers 11 --hid 384 --lr 0.0006 --bs 16 --seed 36 --epochs 8 $T5 > logs/G5_tcn384r.log 2>&1 ) &
sleep 240
( waitfree 6500; python train.py --name G5_gru320 --layers 1 --hid 320 --seed 29 --epochs 8 $T5 > logs/G5_gru320.log 2>&1
  waitfree 6500; python train.py --name G5_gru2x192 --layers 2 --hid 192 --seed 30 --epochs 8 $T5 > logs/G5_gru2x192.log 2>&1 ) &
sleep 240
( waitfree 6000; python teacher.py 6 G5_tcn192 G5_tcn256 G5_tf BG6_tcn256 BG2_tcn192 BG5_tf384 > logs/teacher6.log 2>&1
  grep -q DONE logs/teacher6.log || exit 1
  T6="--maskw data/train_pm.npy --teacher data/train_tch6.npy --kd 30 --dist 1.0"
  waitfree 9000; python train.py --name G6_tcn256 --cell tcn --layers 11 --hid 256 --lr 0.001 --seed 31 --epochs 14 $T6 > logs/G6_tcn256.log 2>&1 &
  sleep 300; waitfree 6500; python train.py --name G6_gru256 --layers 1 --hid 256 --seed 33 --epochs 8 $T6 > logs/G6_gru256.log 2>&1
  wait ) &
wait
python ens_stack.py G6_tcn256 G6_gru256 G5_tcn384r G5_tcn192 G5_tcn256 G5_tf BG6_tcn256 BG2_tcn192 BG5_tf384 G5_gru256 G5_gru320 > logs/round13_eval.log 2>&1
echo ROUND13_DONE >> logs/round13_eval.log
