#!/bin/bash
# RT44 = LRU family on BOTH sides, RT32's structure: A = PAL160_s96/s197 (teacher E8AL = 6 LE8A + 4 LE8LRUA, width 160; trained on s3)
# B = QL_s96/s197 (teacher LTL) + LX_s96 (old). Waits for PAL_DONE (s3) and RT42_DONE (main). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
until timeout 40 ssh -p 15893 -o StrictHostKeyChecking=no -o ConnectTimeout=15 root@183.88.235.132 'grep -qx PAL_DONE /workspace/cx/logs/queue_lab.out' 2>/dev/null && grep -qx RT42_DONE logs/queue_lab.out; do sleep 60; done
for s in 96 197; do scp -q -P 15893 -o StrictHostKeyChecking=no root@183.88.235.132:/workspace/cx/runs/PAL160_s${s}_last.pt runs/ < /dev/null; done
python make_csub6.py sub/RT44 --a runs/PAL160_s96_last.pt runs/PAL160_s197_last.pt --b runs/QL_s96_last.pt runs/QL_s197_last.pt runs/LX_s96_last.pt > logs/rt44_build.log 2>&1
ref311/bin/python check_submission.py sub/RT44 40 > logs/check_RT44_40.log 2>&1
cp sub/RT44.zip /workspace/submission_RT44_LRU_AB.zip && echo RT44_DONE >> logs/queue_lab.out
