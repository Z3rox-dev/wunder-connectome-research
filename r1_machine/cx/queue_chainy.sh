#!/bin/bash
# orchestrator (main): waits RBFY2_DONE (s2) + RBFY3_DONE (s3), relays RBFY s500/s600/s197 from s3 to s2, starts job_chain2y.sh there.
cd /workspace/cx
q() { timeout 40 ssh -p $1 -o StrictHostKeyChecking=no -o ConnectTimeout=15 $2 "$3" 2>/dev/null; }
until q 7774 root@142.115.153.129 'grep -q RBFY2_DONE /workspace/cx/logs/queue_lab.out' && q 15893 root@183.88.235.132 'grep -q RBFY3_DONE /workspace/cx/logs/queue_lab.out'; do sleep 60; done
mkdir -p /dev/shm/relay
for s in 500 600 197; do scp -q -P 15893 -o StrictHostKeyChecking=no root@183.88.235.132:/workspace/cx/runs/RBFY_s$s.pt /dev/shm/relay/ < /dev/null; done
scp -q -P 7774 -o StrictHostKeyChecking=no /dev/shm/relay/*.pt root@142.115.153.129:/workspace/cx/runs/ < /dev/null && rm -rf /dev/shm/relay
scp -q -P 7774 -o StrictHostKeyChecking=no job_chain2y.sh root@142.115.153.129:/workspace/cx/ < /dev/null
q 7774 root@142.115.153.129 'cd /workspace/cx; ls runs/RBFY_s500.pt runs/RBFY_s96.pt && (setsid nohup ./job_chain2y.sh > logs/job_chain2y.out 2>&1 < /dev/null &)'
echo CHAINY_LAUNCHED >> logs/queue_lab.out
