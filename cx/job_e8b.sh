#!/bin/bash
# 2026-11-07: second A-side lineage E8B = LE8A recipe (production, train + ALL valid x3, kd 0, 8 ep) with fresh seeds 700-1200, then teacher.py E8B.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
K="--addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4"
for wave in "700 800 900" "1000 1100 1200"; do
  pids=""; for s in $wave; do python train.py --name LE8B_s$s $K --seed $s > logs/LE8B_s$s.log 2>&1 & pids="$pids $!"; sleep 20; done
  for p in $pids; do wait $p; done
done
for s in 700 800 900 1000 1100 1200; do grep -q 'DONE best' logs/LE8B_s$s.log || { echo E8B_FAIL_s$s >> logs/queue_e8b.out; exit 1; }; done
ln -sf /dev/shm/train_tchE8B.npy data/train_tchE8B.npy; ln -sf /dev/shm/valid_tchE8B.npy data/valid_tchE8B.npy
python teacher.py E8B LE8B_s700 LE8B_s800 LE8B_s900 LE8B_s1000 LE8B_s1100 LE8B_s1200 > logs/teacher_E8B.log 2>&1 || { echo E8B_FAIL_teacher >> logs/queue_e8b.out; exit 1; }
echo E8B_DONE >> logs/queue_e8b.out
