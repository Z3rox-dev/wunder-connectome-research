#!/bin/bash
# RT52mid = RT52 minus one A model (A = PARF_s96 only; B = QBRF_s96/s197 + LX_s96F as RT52). Safe-time final candidate between RT52 (~47-51 min site) and RT52lite (~29 min est.).
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
python make_csub6.py sub/RT52mid --a runs/PARF_s96_last.pt --b runs/QBRF_s96_last.pt runs/QBRF_s197_last.pt runs/LX_s96F_last.pt > logs/rt52mid_build.log 2>&1 || { echo RT52MID_FAIL >> logs/queue_lab.out; exit 1; }
ref311/bin/python check_submission.py sub/RT52mid 40 > logs/check_RT52mid_40.log 2>&1
cp sub/RT52mid.zip /workspace/submission_RT52mid_A1_B3.zip && echo RT52MID_DONE >> logs/queue_lab.out || echo RT52MID_FAIL >> logs/queue_lab.out
