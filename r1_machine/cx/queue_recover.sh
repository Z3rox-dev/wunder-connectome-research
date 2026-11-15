#!/bin/bash
# Recovery after box reboot 2026-10-15 17:35. G8_tcn256.pt (91%, lr ~2e-5) used as is. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T8="--maskw data/train_pm.npy --teacher data/train_tch8.npy --kd 30 --dist 1.0 --lr 0.001 --bs 16 --chunk 1000 --epochs 14"
( python teacher.py 9 G8_tcn256 MG8_d256L3 G7_tcn256 MG7_d256L3 MG8_d192L2_e14 MG8_d192L2_e14s2 > logs/teacher9.log 2>&1
  grep -q DONE logs/teacher9.log || { echo TEACHER9_FAILED; exit 1; }
  waitfree 9000; python train.py --name MG9_d192L2_e14 --cell mingru-H192 --layers 2 --hid 192 --seed 96 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch9.npy --kd 30 --dist 1.0 --lr 0.001 > logs/MG9_d192L2_e14.log 2>&1
  echo MG9_DONE ) &
sleep 120
waitfree 7000; python train.py --name AB_gru256chrono $T8 --cell gru --layers 1 --hid 256 --chrono 1000 --seed 104 > logs/AB_gru256chrono.log 2>&1 & sleep 300
waitfree 7000; python train.py --name AB_gru256 $T8 --cell gru --layers 1 --hid 256 --seed 105 > logs/AB_gru256.log 2>&1 & sleep 300
waitfree 7000; python train.py --name AB_grublock $T8 --layers 2 --hid 192 --cell mingru-H192-g1 --seed 101 > logs/AB_grublock.log 2>&1 & sleep 300
waitfree 7000; python train.py --name AB_gruplain $T8 --layers 2 --hid 192 --cell gru --seed 103 > logs/AB_gruplain.log 2>&1 &
wait
python eval_mix.py MG9_d192L2_e14 AB_gru256chrono AB_gru256 AB_grublock AB_mgnomlp AB_gruplain MG8_d192L2_e14 MG8_d192L2_e14s2 > logs/recover_eval.log 2>&1; echo ALL_DONE
