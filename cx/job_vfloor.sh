#!/bin/bash
# VFLOOR test (in-period A-side judge): rebuild teacher E8 (6 LE8F members, as STE8), then kr students with --vfloor 0 (valid rows weight = true mask only; train rows keep maskfloor .1) seeds 96/197 vs existing controls STE8_s96/s197 (and s300/s400). V2.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
fail() { echo VFLOOR_FAIL >> logs/queue_lab.out; exit 1; }
ln -sf /dev/shm/train_tchE8.npy data/train_tchE8.npy; ln -sf /dev/shm/valid_tchE8.npy data/valid_tchE8.npy
python teacher.py E8 LE8F_s96 LE8F_s197 LE8F_s300 LE8F_s400 LE8F_s500 LE8F_s600 > logs/teacher_E8b.log 2>&1 || fail
grep -q DONE logs/teacher_E8b.log || fail
SK="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchE8.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --graph 1"
python train.py --name STE8V0_s96 $SK --vfloor 0 --seed 96 > logs/STE8V0_s96.log 2>&1 & sleep 60
python train.py --name STE8V0_s197 $SK --vfloor 0 --seed 197 > logs/STE8V0_s197.log 2>&1 & wait
for s in 96 197; do [ -f runs/STE8V0_s${s}_last.pt ] || fail; done
python eval_mix.py STE8V0_s96 STE8V0_s197 STE8_s96 STE8_s197 > /dev/null 2>&1
python plots/v2abs.py STE8V0_s96 STE8V0_s197 STE8_s96 STE8_s197 > logs/vfloor.log 2>&1
echo VFLOOR_DONE >> logs/queue_lab.out
