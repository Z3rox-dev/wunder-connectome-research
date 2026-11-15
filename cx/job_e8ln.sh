#!/bin/bash
# E8LN: teacher = 5 LE8F + 5 LDN (nb 33 / CE 2 label members; V2 ensemble .6923 vs E8 .6916, diversity not size).
# kr students STE8LN s300/s400 (graph) vs STE8 s300/s400 (.6923/.6922, pair .6927). Writes E8LN_DONE / E8LN_FAIL.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
fail() { echo "E8LN_FAIL $1" >> logs/e8ln.log; echo E8LN_FAIL >> logs/queue_lab.out; exit 1; }
ln -sf /dev/shm/train_tchE8LN.npy data/train_tchE8LN.npy; ln -sf /dev/shm/valid_tchE8LN.npy data/valid_tchE8LN.npy
python teacher.py E8LN LE8F_s96 LE8F_s197 LE8F_s300 LE8F_s400 LE8F_s500 LDN_s96 LDN_s197 LDN_s300 LDN_s400 LDN_s500 > logs/teacher_E8LN.log 2>&1 || fail teacher
grep -q DONE logs/teacher_E8LN.log || fail teacher
SK="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchE8LN.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --fast 1 --graph 1"
python train.py --name STE8LN_s300 $SK --seed 300 > logs/STE8LN_s300.log 2>&1 & sleep 60
python train.py --name STE8LN_s400 $SK --seed 400 > logs/STE8LN_s400.log 2>&1 & wait
for s in 300 400; do [ -f runs/STE8LN_s$s.pt ] || fail student; done
python eval_mix.py STE8LN_s300 STE8LN_s400 STE8_s300 STE8_s400 > /dev/null 2>&1
{ python plots/v2abs.py STE8LN_s300 STE8LN_s400 STE8_s300 STE8_s400; python plots/v2ens.py STE8LN_s300+STE8LN_s400 STE8_s300+STE8_s400; } >> logs/e8ln.log 2>&1
echo E8LN_DONE >> logs/queue_lab.out
