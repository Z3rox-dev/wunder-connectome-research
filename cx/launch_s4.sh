#!/bin/bash
cd /workspace/cx
until grep -q SYNC_DONE logs/sync_s4.log 2>/dev/null; do sleep 60; done
if grep -q FAILED logs/sync_s4.log; then echo "sync had FAILED slices - not launching"; exit 1; fi
SSH="ssh -p 35768 -o StrictHostKeyChecking=no -o ConnectTimeout=30"
rsync -a -e "$SSH" common.py train.py eval_mix.py queue_c1.sh root@154.68.174.226:/workspace/cx/
rsync -a -e "$SSH" plots/regime4_v2.py plots/cluster_eval.py root@154.68.174.226:/workspace/cx/plots/
$SSH root@154.68.174.226 'cd /workspace/cx; nohup bash -c "./queue_c1.sh > logs/queue_c1.log 2>&1" > /dev/null 2>&1 < /dev/null &' < /dev/null
echo LAUNCHED
