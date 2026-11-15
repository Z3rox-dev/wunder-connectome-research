#!/bin/bash
# RT48 decision support (main): more seeds of the A-side local chain: kr students of E8 (6 LE8F) vs E8L (E8 + 3 LE8LRU), seeds 300/400,
# plus s96/s197 re-evaluated here -> 4-seed comparison of small-tick regimes (A side). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
python teacher.py E8 LE8F_s96 LE8F_s197 LE8F_s300 LE8F_s400 LE8F_s500 LE8F_s600 > logs/teacher_E8_rb.log 2>&1 || { echo A4S_FAIL >> logs/queue_lab.out; exit 1; }
for f in train_tchE8L.npy valid_tchE8L.npy; do scp -q -P 15893 -o StrictHostKeyChecking=no root@183.88.235.132:/workspace/cx/data/$f /dev/shm/ < /dev/null; done
for n in STE8_s96 STE8_s197 STE8L_s96 STE8L_s197; do scp -q -P 15893 -o StrictHostKeyChecking=no root@183.88.235.132:/workspace/cx/runs/$n.pt runs/ < /dev/null; done
SK="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --graph 1"
for s in 300 400; do
  python train.py --name STE8_s$s $SK --teacher data/train_tchE8.npy --seed $s > logs/STE8_s$s.log 2>&1 &
  sleep 60
  python train.py --name STE8L_s$s $SK --teacher /dev/shm/train_tchE8L.npy --seed $s > logs/STE8L_s$s.log 2>&1 &
  wait
done
python eval_mix.py STE8_s96 STE8_s197 STE8_s300 STE8_s400 STE8L_s96 STE8L_s197 STE8L_s300 STE8L_s400 > logs/a4s_eval.log 2>&1
{ python plots/v2abs.py STE8_s96 STE8_s197 STE8_s300 STE8_s400 STE8L_s96 STE8L_s197 STE8L_s300 STE8L_s400; python plots/v2ens.py STE8_s96+STE8_s197 STE8_s300+STE8_s400 STE8L_s96+STE8L_s197 STE8L_s300+STE8L_s400; } > logs/a4s.log 2>&1
rm -f /dev/shm/train_tchE8L.npy /dev/shm/valid_tchE8L.npy
echo A4S_DONE >> logs/queue_lab.out
