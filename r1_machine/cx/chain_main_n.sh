#!/bin/bash
# 11-10 main side of the SECOND mirror round: wait for LQN s96/197/300 (one automatic relaunch on a crash), ship them to s2, then QDFM16 s96/197/300 (in-period mirror members with 16 epochs: where is the optimum?).  Markers: logs/chain_n.status
cd /workspace/cx; ST=logs/chain_n.status; SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -p35988"; echo "START $(date -u +%H:%M)" >> $ST
for s in 96 197 300; do
  r=0
  until grep -q "LQN_s${s}_DONE" logs/PROD_queue.status 2>/dev/null; do
    if grep -q "LQN_s${s}_FAIL" logs/PROD_queue.status 2>/dev/null; then
      [ $r -ge 1 ] && { echo "LQN_s${s}_MISSING $(date -u +%H:%M)" >> $ST; break; }
      r=$((r+1)); sed -i "/^LQN_s${s}_FAIL$/d" logs/PROD_queue.status; echo "RETRY LQN_s$s $(date -u +%H:%M)" >> $ST
      (CX_QTD=1 setsid nohup ./job_prod.sh LQN $s "--mirror exact --pmirror 0.5 --epochs 12" > /dev/null 2>&1 < /dev/null &)
    fi
    sleep 20
  done
done
for t in 1 2 3 4 5 6; do timeout 120 rsync -a -e "$SSH" $(ls runs/LQN_s96.pt runs/LQN_s197.pt runs/LQN_s300.pt 2>/dev/null) root@ssh6.vast.ai:/workspace/cx/runs/ < /dev/null && { echo "MEMBERS_SHIPPED $(date -u +%H:%M)" >> $ST; break; }; sleep 20; done
while ps -eo args | grep -q "[t]rain.py --name"; do sleep 15; done; sleep 5
for s in 96 197 300; do (CX_QTD=1 setsid nohup ./job_inp.sh QDFM16 $s "--mirror exact --pmirror 0.5 --epochs 16" > /dev/null 2>&1 < /dev/null &); sleep 45; done
echo "QDFM16_LAUNCHED $(date -u +%H:%M)" >> $ST
