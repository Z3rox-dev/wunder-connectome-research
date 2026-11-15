#!/bin/bash
# (main) orchestrate the period-transfer test: collect train-only label members LE8T from support-2/3, push them to support-4, start job_s4x.sh there. Never stops machines; never submits.
cd /workspace/cx
get() { until timeout 30 ssh -p $1 -o StrictHostKeyChecking=no root@$2 "grep -q 'DONE best' /workspace/cx/logs/$3.log" < /dev/null 2>/dev/null; do sleep 60; done; scp -q -P $1 -o StrictHostKeyChecking=no root@$2:/workspace/cx/runs/$3.pt runs/ < /dev/null; }
get 7774 142.115.153.129 LE8T_s300; get 7774 142.115.153.129 LE8T_s400; get 15893 183.88.235.132 LE8T_s500; get 15893 183.88.235.132 LE8T_s600
scp -q -P 35768 -o StrictHostKeyChecking=no runs/LE8T_s300.pt runs/LE8T_s400.pt runs/LE8T_s500.pt runs/LE8T_s600.pt job_s4x.sh root@154.68.174.226:/workspace/cx/runs/ < /dev/null
timeout 60 ssh -p 35768 -o StrictHostKeyChecking=no root@154.68.174.226 "cd /workspace/cx; mv runs/job_s4x.sh .; nohup ./job_s4x.sh > /dev/null 2>&1 < /dev/null &" < /dev/null
echo XFER_LAUNCHED >> logs/queue_lab.out
