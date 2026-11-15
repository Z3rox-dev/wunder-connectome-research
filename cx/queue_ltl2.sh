#!/bin/bash
# rebuild production teacher LTL (RT42's B teacher) on main after the LRU-student test frees the GPU (first attempt OOM next to training).
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export CX_FASTSCAN=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -qx LRUST_DONE logs/queue_lab.out || grep -qx LRUST_FAIL logs/queue_lab.out; do sleep 30; done
python teacher.py LTL LE8A_s96 LE8A_s197 LE8A_s300 LE8A_s400 LE8A_s500 LE8A_s600 LE8TCNA_s96 LE8TCNA_s197 LE8TCNA_s300 LE8TCNA_s400 LE8LRUA_s96 LE8LRUA_s197 LE8LRUA_s300 LE8LRUA_s400 > logs/teacher_LTL2.log 2>&1
grep -q DONE logs/teacher_LTL2.log && echo LTL2_DONE >> logs/queue_lab.out || echo LTL2_FAIL >> logs/queue_lab.out
