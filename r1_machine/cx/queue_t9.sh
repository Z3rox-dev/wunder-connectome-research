#!/bin/bash
# Generation 9: big students of teacher8 -> teacher9 -> deployable minGRU student. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T8="--maskw data/train_pm.npy --teacher data/train_tch8.npy --kd 30 --dist 1.0 --lr 0.001"
waitfree 9000; python train.py --name MG8_d256L3 --cell mingru-H256 --layers 3 --hid 256 --seed 94 --bs 16 --chunk 1000 --epochs 14 $T8 > logs/MG8_d256L3.log 2>&1 & sleep 400
waitfree 9000; python train.py --name G8_tcn256 --cell tcn --layers 11 --hid 256 --seed 95 --epochs 14 $T8 > logs/G8_tcn256.log 2>&1 &
wait
grep -q "^DONE" logs/MG8_d256L3.log && grep -q "^DONE" logs/G8_tcn256.log || { echo GEN9_BIG_FAILED; exit 1; }
python ens_stack.py G8_tcn256 MG8_d256L3 G7_tcn256 MG7_d256L3 MG8_d192L2_e14 MG8_d192L2_e14s2 > logs/gen9_ens.log 2>&1
waitfree 7000; python teacher.py 9 G8_tcn256 MG8_d256L3 G7_tcn256 MG7_d256L3 MG8_d192L2_e14 MG8_d192L2_e14s2 > logs/teacher9.log 2>&1
grep -q DONE logs/teacher9.log || { echo TEACHER9_FAILED; exit 1; }
waitfree 9000; python train.py --name MG9_d192L2_e14 --cell mingru-H192 --layers 2 --hid 192 --seed 96 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch9.npy --kd 30 --dist 1.0 --lr 0.001 > logs/MG9_d192L2_e14.log 2>&1
python eval_mix.py MG9_d192L2_e14 MG8_d192L2_e14 MG8_d192L2_e14s2 > logs/gen9_eval.log 2>&1; echo GEN9_DONE
