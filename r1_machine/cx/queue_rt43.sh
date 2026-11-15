#!/bin/bash
# RT43 = both new levers: A = PA160 x2 (width 160, frees time) + B = QL_s96/s197 (LRU teacher LTL) + LX_s96/s197 (old teacher) = RT41 with the LRU teacher.
# Waits for RT42_DONE (QL students). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
until grep -qx RT42_DONE logs/queue_lab.out; do sleep 60; done
python make_csub6.py sub/RT43 --a runs/PA160_s96_last.pt runs/PA160_s197_last.pt --b runs/QL_s96_last.pt runs/QL_s197_last.pt runs/LX_s96_last.pt runs/LX_s197_last.pt > logs/rt43_build.log 2>&1
ref311/bin/python check_submission.py sub/RT43 40 > logs/check_RT43_40.log 2>&1
cp sub/RT43.zip /workspace/submission_RT43_A160_B4_LRUteacher.zip && echo RT43_DONE >> logs/queue_lab.out
