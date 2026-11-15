#!/bin/bash
# Main box: when the copy to support box 2 is verified, push the latest code and start queue_s2a.sh there.
cd /workspace/cx
until grep -q SYNC_DONE logs/sync_s2c.log 2>/dev/null; do sleep 60; done
if grep -q FAILED logs/sync_s2c.log; then echo "sync had FAILED slices - not launching"; exit 1; fi
SSH="ssh -p 7774 -o StrictHostKeyChecking=no -o ConnectTimeout=30"
rsync -a -e "$SSH" train.py common.py eval_mix.py queue_s2a.sh root@142.115.153.129:/workspace/cx/
rsync -a -e "$SSH" plots/regime4_v2.py root@142.115.153.129:/workspace/cx/plots/
$SSH root@142.115.153.129 'cd /workspace/cx; nohup bash -c "./queue_s2a.sh > logs/queue_s2a.log 2>&1" > /dev/null 2>&1 < /dev/null &' < /dev/null
echo LAUNCHED
