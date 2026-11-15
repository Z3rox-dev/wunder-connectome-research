#!/bin/bash
# relay: after LTL2_DONE on main, copy LTL to s3 and start job_qlr.sh there.
cd /workspace/cx
until grep -qx LTL2_DONE logs/queue_lab.out || grep -qx LTL2_FAIL logs/queue_lab.out; do sleep 30; done
grep -qx LTL2_DONE logs/queue_lab.out || exit 1
scp -q -P 15893 -o StrictHostKeyChecking=no /dev/shm/train_tchLTL.npy /dev/shm/valid_tchLTL.npy job_qlr.sh root@183.88.235.132:/workspace/cx/data/ < /dev/null
timeout 40 ssh -p 15893 -o StrictHostKeyChecking=no root@183.88.235.132 'cd /workspace/cx; mv data/job_qlr.sh .; (setsid nohup ./job_qlr.sh > logs/job_qlr.out 2>&1 < /dev/null &)' < /dev/null
echo QLR3_LAUNCHED >> logs/queue_lab.out
