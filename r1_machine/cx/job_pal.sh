#!/bin/bash
# A-side production with the LRU family (support-3): teacher E8AL = 6 LE8A + 4 LE8LRUA (all valid) -> A students PAL160_s96/s197 (PA recipe, width 160,
# --graph 1) for RT44 = A PAL160 x2 / B QL x2 + LX_s96/s197. Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python teacher.py E8AL LE8A_s96 LE8A_s197 LE8A_s300 LE8A_s400 LE8A_s500 LE8A_s600 LE8LRUA_s96 LE8LRUA_s197 LE8LRUA_s300 LE8LRUA_s400 > logs/teacher_E8AL.log 2>&1
grep -q DONE logs/teacher_E8AL.log || { echo PAL_FAIL >> logs/queue_lab.out; exit 1; }
A="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H160 --layers 2 --hid 160 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchE8AL.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1"
python train.py --name PAL160_s96 $A --seed 96 > logs/PAL160_s96.log 2>&1 &
sleep 60
python train.py --name PAL160_s197 $A --seed 197 > logs/PAL160_s197.log 2>&1 &
wait
echo PAL_DONE >> logs/queue_lab.out
