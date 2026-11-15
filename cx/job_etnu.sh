#!/bin/bash
# 2026-11-06: train-only teacher WITHOUT front-end (ETNU = 6 ABNOUM label members) -> no-front-end students STNUNU s300/s400 (no hold). Compare with STKHNU (ETT teacher) on hold->valid.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
fail() { echo "ETNU_FAIL $1" >> logs/queue_lab.out; exit 1; }
L="--addvalid v1 --vrep 0 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --teacher data/train_tch10.npy --kd 0 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --dist 1.0 --compile 1 --evals 2 --nseq 0 --fast 1 --graph 1 --maskw data/train_pm.npy"
nrun() { pgrep -fc "^/venv/main/bin/python train.py --name"; }
launch() { while [ $(nrun) -ge 3 ]; do sleep 20; done; n=$1; shift; /venv/main/bin/python train.py --name $n "$@" > logs/$n.log 2>&1 & sleep 45; }
for s in 500 600 700 800; do launch ABNOUM_s$s $L --seed $s; done
wait
for s in 500 600 700 800; do grep -q "DONE best" logs/ABNOUM_s$s.log || fail member$s; done
ln -sf /dev/shm/train_tchETNU.npy data/train_tchETNU.npy; ln -sf /dev/shm/valid_tchETNU.npy data/valid_tchETNU.npy
/venv/main/bin/python teacher.py ETNU ABNOUM_s300 ABNOUM_s400 ABNOUM_s500 ABNOUM_s600 ABNOUM_s700 ABNOUM_s800 > logs/teacher_ETNU.log 2>&1 || fail teacher
grep -q DONE logs/teacher_ETNU.log || fail teacher
X="--addvalid all --vrep 0 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchETNU.npy --kd 30 --dist 1.0 --lr 0.001 --compile 1 --evals 2 --fast 1 --graph 1"
for s in 300 400; do launch STNUNU_s$s $X --seed $s; done
wait
echo ETNU_FINISHED_20261106 >> logs/queue_lab.out
