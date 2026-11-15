#!/bin/bash
# Main box: when the copy to support box 3 is verified, push the latest code and start queue_s3a.sh there.
cd /workspace/cx
until grep -q SYNC_DONE logs/sync_s3.log 2>/dev/null; do sleep 60; done
if grep -q FAILED logs/sync_s3.log; then echo "sync had FAILED slices - not launching"; exit 1; fi
SSH="ssh -p 15893 -o StrictHostKeyChecking=no -o ConnectTimeout=30"
rsync -a -e "$SSH" common.py train.py eval_mix.py queue_s3a.sh root@183.88.235.132:/workspace/cx/
rsync -a -e "$SSH" plots/regime4_v2.py root@183.88.235.132:/workspace/cx/plots/
$SSH root@183.88.235.132 'cd /workspace/cx; nohup bash -c "./queue_s3a.sh > logs/queue_s3a.log 2>&1" > /dev/null 2>&1 < /dev/null &' < /dev/null
echo LAUNCHED
