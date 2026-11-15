#!/bin/bash
# PRODUCTION teacher E8A (site): 6 label members kd 0, 8 ep, train + ALL valid x3 (s96 on support-3, s400 on support-4, the rest here),
# teacher.py -> /dev/shm/train_tchE8A.npy, and the mixed production teacher MXA = (tch12R2 + E8A)/2. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
until grep -q ST_STMX_DONE logs/queue_lab.out 2>/dev/null; do sleep 60; done
for s in 197 300 500 600; do ./queue_lab.sh LE8A 0 "--epochs 8 --addvalid all --teacher data/train_tch10.npy" $s; done
fetch() { until timeout 30 ssh -p $1 -o StrictHostKeyChecking=no root@$2 "grep -q 'DONE best' /workspace/cx/logs/$3.log" < /dev/null 2>/dev/null; do sleep 60; done; scp -q -P $1 -o StrictHostKeyChecking=no root@$2:/workspace/cx/runs/$3.pt runs/ < /dev/null; }
fetch 15893 183.88.235.132 LE8A_s96; fetch 35768 154.68.174.226 LE8A_s400
ln -sf /dev/shm/train_tchE8A.npy data/train_tchE8A.npy; ln -sf /dev/shm/valid_tchE8A.npy data/valid_tchE8A.npy
python teacher.py E8A LE8A_s96 LE8A_s197 LE8A_s300 LE8A_s400 LE8A_s500 LE8A_s600 > logs/teacher_E8A.log 2>&1
python mix_teacher.py /dev/shm/train_tchMXA.npy /dev/shm/train_tch12R2.npy /dev/shm/train_tchE8A.npy > logs/mix_MXA.log 2>&1
echo PROD1_DONE >> logs/queue_lab.out
