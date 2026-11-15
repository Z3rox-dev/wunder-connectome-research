#!/bin/bash
# OUT-OF-PERIOD DIVERSITY TEST. Train-only teacher ETT (6 early-stopped train-only minGRU label members) -> train-only lx students STETT s96/s197
# (LXT recipe: subset_all, no valid, KD 30, sx 256,2048). Compare with LXT (students of the old train-only teacher tch12): same-teacher vs mixed
# ensembles on ALL VALID (new period, like the test) vs the in-period analog on V2. Writes ETT_DONE / ETT_FAIL.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
fail() { echo "ETT_FAIL $1" >> logs/ett.log; echo ETT_FAIL >> logs/queue_lab.out; exit 1; }
ln -sf /dev/shm/train_tchETT.npy data/train_tchETT.npy; ln -sf /dev/shm/valid_tchETT.npy data/valid_tchETT.npy
python teacher.py ETT LE8T_s300 LE8T_s400 LE8T_s500 LE8T_s600 LE8TF2_s900 LE8TF2_s1000 > logs/teacher_ETT.log 2>&1 || fail teacher
grep -q DONE logs/teacher_ETT.log || fail teacher
echo TEACHER_ETT_DONE >> logs/queue_lab.out
X="--subset data/subset_all.npy --addvalid all --vrep 0 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchETT.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --fast 1 --graph 1"
python train.py --name STETT_s96 $X --seed 96 > logs/STETT_s96.log 2>&1 & sleep 60
python train.py --name STETT_s197 $X --seed 197 > logs/STETT_s197.log 2>&1 & wait
for s in 96 197; do [ -f runs/STETT_s${s}_last.pt ] || fail student; done
echo ETT_DONE >> logs/queue_lab.out
