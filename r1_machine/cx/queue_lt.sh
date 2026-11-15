#!/bin/bash
# PACKAGE-LEVEL test of the long-memory large-tick teacher: LT = 6 LE8F + 5 LE8TCN (local, V1x3) -> lx students STLT s96/s197 -> routed
# A = STE8 pair / B = STLT (+ VAlx) vs RT29 analog (r3 .4344). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
ln -sf /dev/shm/train_tchLT.npy data/train_tchLT.npy; ln -sf /dev/shm/valid_tchLT.npy data/valid_tchLT.npy
python teacher.py LT LE8F_s96 LE8F_s197 LE8F_s300 LE8F_s400 LE8F_s500 LE8F_s600 LE8TCN_s96 LE8TCN_s197 LE8TCN_s300 LE8TCN_s400 LE8TCN_s500 > logs/teacher_LT.log 2>&1
./queue_st.sh STLT /dev/shm/train_tchLT.npy lx "96 197"
python plots/v2route.py "STE8_s96+STE8_s197/STLT_s96+STLT_s197" "STE8_s96+STE8_s197/STLT_s96+STLT_s197+VAlx_s96+VAlx_s197" "STE8_s96+STE8_s197/STLT_s96+STLT_s197+STE8lx_s96+STE8lx_s197" "STE8_s96+STE8_s197/STE8lx_s96+STE8lx_s197+VAlx_s96+VAlx_s197" > logs/lt_route.log 2>&1
echo LT_DONE >> logs/queue_lab.out
