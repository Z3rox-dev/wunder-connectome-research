#!/bin/bash
# After the ETT teacher is built on main: copy it to s2/s3 and start STETT s400 (s2, after LXT_s400) / s300 (s3, after LXT_s300).
cd /workspace/cx
until grep -qxE "TEACHER_ETT_DONE|ETT_FAIL" logs/queue_lab.out; do sleep 30; done
grep -qx ETT_FAIL logs/queue_lab.out && exit 1
for h in "7774 root@142.115.153.129 400" "15893 root@183.88.235.132 300"; do set -- $h
  scp -q -o StrictHostKeyChecking=no -P $1 /dev/shm/train_tchETT.npy /dev/shm/valid_tchETT.npy $2:/dev/shm/ && \
  scp -q -o StrictHostKeyChecking=no -P $1 /tmp/claude-0/-workspace/80f324e4-964b-4f96-9c62-5dab9afffa50/scratchpad/job_stett_remote.sh $2:/workspace/cx/ && \
  ssh -o StrictHostKeyChecking=no -p $1 $2 "cd /workspace/cx; chmod +x job_stett_remote.sh; (setsid nohup ./job_stett_remote.sh $3 $3 > /dev/null 2>&1 < /dev/null &)" 2>/dev/null
done
echo ETT_DIST_DONE >> logs/queue_lab.out
