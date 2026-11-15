#!/bin/bash
# BORN-AGAIN G2 teacher = 8 new-generation students (STE8, STMX, STE8lx, STMXlx x2 seeds) + 6 early-stopped label models (LE8F) -> students STG2 (kr recipe)
# -> logs/st_v2_STG2.log. Starts when PA_s197 is done (main GPU). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "DONE best" logs/PA_s197.log 2>/dev/null; do sleep 60; done
ln -sf /dev/shm/train_tchG2.npy data/train_tchG2.npy; ln -sf /dev/shm/valid_tchG2.npy data/valid_tchG2.npy
python teacher.py G2 STE8_s96 STE8_s197 STMX_s96 STMX_s197 STE8lx_s96 STE8lx_s197 STMXlx_s96 STMXlx_s197 LE8F_s96 LE8F_s197 LE8F_s300 LE8F_s400 LE8F_s500 LE8F_s600 > logs/teacher_G2.log 2>&1
./queue_st.sh STG2 /dev/shm/train_tchG2.npy kr "96 197"
