#!/bin/bash
# orchestrator (main): waits RBF2_DONE (s2) + RBF3_DONE (s3), relays RBF05 s96/s197 (s4), s500/s600 (s3) and STE8 controls to s2, starts job_chain2.sh there.
cd /workspace/cx
q() { timeout 40 ssh -p $1 -o StrictHostKeyChecking=no -o ConnectTimeout=15 $2 "$3" 2>/dev/null; }
S2="7774 root@142.115.153.129"; S3="15893 root@183.88.235.132"; S4="35768 root@154.68.174.226"
until q $S2 'grep -q RBF2_DONE /workspace/cx/logs/queue_lab.out' && q $S3 'grep -q RBF3_DONE /workspace/cx/logs/queue_lab.out'; do sleep 60; done
mkdir -p /dev/shm/relay
for s in 96 197; do scp -q -P 35768 -o StrictHostKeyChecking=no root@154.68.174.226:/workspace/cx/runs/RBF05_s$s.pt /dev/shm/relay/ < /dev/null; done
for s in 500 600; do scp -q -P 15893 -o StrictHostKeyChecking=no root@183.88.235.132:/workspace/cx/runs/RBF05_s$s.pt /dev/shm/relay/ < /dev/null; done
cp runs/STE8_s96.pt runs/STE8_s197.pt /dev/shm/relay/
scp -q -P 7774 -o StrictHostKeyChecking=no /dev/shm/relay/*.pt root@142.115.153.129:/workspace/cx/runs/ < /dev/null && rm -rf /dev/shm/relay
q $S2 'cd /workspace/cx; ls runs/RBF05_s96.pt runs/RBF05_s500.pt runs/STE8_s96.pt && (setsid nohup ./job_chain2.sh > logs/job_chain2.out 2>&1 < /dev/null &)'
echo CHAINRB_LAUNCHED >> logs/queue_lab.out
