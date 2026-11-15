#!/bin/bash
# After the wide/deep replicas, two more LDN confirmation seeds on main (s400, s500), concurrently.
cd /workspace/cx
until grep -qx WIDEM_DONE logs/queue_lab.out; do sleep 30; done
./job_ldn.sh 400 data/train_tch10.npy & sleep 60
./job_ldn.sh 500 data/train_tch10.npy & wait
echo LDNM_DONE >> logs/queue_lab.out
