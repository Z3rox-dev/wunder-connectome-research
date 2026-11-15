#!/bin/bash
# C-set teacher test OUT OF PERIOD: train-only teacher LRT = 3 LRU-T + 1 TCN-T (only the families strong on the routed cluster) -> train-only LRU students
# STLRT2 s96 (main) / s197 (s3) vs STLRT (teacher ETTL = 6 minGRU-T + 3 LRU-T) on the routed cluster of all valid. Writes LRT_DONE / LRT_FAIL.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
fail() { echo "LRT_FAIL $1" >> logs/queue_lab.out; exit 1; }
ln -sf /dev/shm/train_tchLRT.npy data/train_tchLRT.npy; ln -sf /dev/shm/valid_tchLRT.npy data/valid_tchLRT.npy
python teacher.py LRT LE8LRUT_s96 LE8LRUT_s197 LE8LRUT_s300 LE8TCNT_s96 > logs/teacher_LRT.log 2>&1 || fail teacher
grep -q DONE logs/teacher_LRT.log || fail teacher
scp -q -o StrictHostKeyChecking=no -P 15893 /dev/shm/train_tchLRT.npy /dev/shm/valid_tchLRT.npy root@183.88.235.132:/dev/shm/ || fail copy
X="--subset data/subset_all.npy --addvalid all --vrep 0 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell lru-N96 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchLRT.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 0 --evals 2 --fast 1 --graph 1"
ssh -o StrictHostKeyChecking=no -p 15893 root@183.88.235.132 "cd /workspace/cx; source /venv/main/bin/activate; export CX_NOPIN=1 CX_FASTSCAN=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; (setsid nohup python train.py --name STLRT2_s197 $X --seed 197 > logs/STLRT2_s197.log 2>&1 < /dev/null &)" 2>/dev/null
python train.py --name STLRT2_s96 $X --seed 96 > logs/STLRT2_s96.log 2>&1 || fail s96
until ssh -o StrictHostKeyChecking=no -p 15893 root@183.88.235.132 'grep -q "^DONE best" /workspace/cx/logs/STLRT2_s197.log' 2>/dev/null; do sleep 60; done
scp -q -o StrictHostKeyChecking=no -P 15893 root@183.88.235.132:/workspace/cx/runs/STLRT2_s197.pt runs/ || fail fetch
python eval_mix.py STLRT2_s96 STLRT2_s197 > /dev/null 2>&1
echo LRT_DONE >> logs/queue_lab.out
