#!/bin/bash
# (support-4) PERIOD-TRANSFER test: train-only teacher ET (6 early-stopped label models, no valid) mixed with train-only teacher12 -> train-only lx students
# (vrep 0) STMXT_s96/s197 -> all-valid judge vs VAlxT (logs/allvalid_MXT.log). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "python train.py --name QA_s" > /dev/null; do sleep 60; done
ln -sf /dev/shm/train_tchET.npy data/train_tchET.npy; ln -sf /dev/shm/valid_tchET.npy data/valid_tchET.npy
python teacher.py ET LE5T_s96 LE5T_s197 LE8T_s300 LE8T_s400 LE8T_s500 LE8T_s600 > logs/teacher_ET.log 2>&1
python mix_teacher.py /dev/shm/train_tchMXT.npy data/train_tch12.npy /dev/shm/train_tchET.npy > logs/mix_MXT.log 2>&1
S="--addvalid v1 --vrep 0 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchMXT.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2"
python train.py --name STMXT_s96 $S --seed 96 > logs/STMXT_s96.log 2>&1 &
sleep 90; python train.py --name STMXT_s197 $S --seed 197 > logs/STMXT_s197.log 2>&1 &
wait
python eval_mix.py STMXT_s96 STMXT_s197 > logs/st_eval_STMXT.log 2>&1
python plots/allvalid.py VAlxT_s96+VAlxT_s197 STMXT_s96 STMXT_s197 STMXT_s96+STMXT_s197 VAlxT_s96+VAlxT_s197+STMXT_s96+STMXT_s197 > logs/allvalid_MXT.log 2>&1
echo XFER_DONE >> logs/queue_lab.out
