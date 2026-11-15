#!/bin/bash
# CONFOUND TEST (user question): teacher NK = 3 OVER-trained (14 ep) label models WITH V1 in training (NOKD0_s96/s197, NOKD0E14_s300)
# -> kr students STNK s96/s197 -> V2. Pairs with STET (early-stopped, NO valid; support-4). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
until grep -q LT_DONE logs/queue_lab.out 2>/dev/null; do sleep 60; done
ln -sf /dev/shm/train_tchNK.npy data/train_tchNK.npy; ln -sf /dev/shm/valid_tchNK.npy data/valid_tchNK.npy
python teacher.py NK NOKD0_s96 NOKD0_s197 NOKD0E14_s300 > logs/teacher_NK.log 2>&1
./queue_st.sh STNK /dev/shm/train_tchNK.npy kr "96 197"
