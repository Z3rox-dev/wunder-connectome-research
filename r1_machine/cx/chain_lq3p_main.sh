#!/bin/bash
# 11-11 (main, detached): after chain_lq3_main.sh -> LQ3P s96/197/300 = production members with CX_QTD=3 + mirror on all regimes + 16 epochs (the 16 epochs move the r3 gain outside c1), one automatic relaunch per crash, then ship to s2.  Markers: logs/chain_lq3.status
cd /workspace/cx; ST=logs/chain_lq3.status; SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -p35988"; X="--mirror exact --pmirror 0.5 --epochs 16"
until grep -q "CHAIN_LQ3_END" $ST 2>/dev/null; do sleep 30; done
while ps -eo args | grep -q "[t]rain.py --name"; do sleep 15; done; sleep 5
for s in 96 197 300; do (CX_QTD=3 setsid nohup ./job_prod.sh LQ3P $s "$X" > /dev/null 2>&1 < /dev/null &); sleep 45; done; sleep 60; echo "LQ3P_LAUNCHED $(date -u +%H:%M)" >> $ST
for s in 96 197 300; do r=0
  until grep -q "LQ3P_s${s}_DONE" logs/PROD_queue.status 2>/dev/null; do
    if grep -q "LQ3P_s${s}_FAIL" logs/PROD_queue.status 2>/dev/null; then
      [ $r -ge 2 ] && { echo "LQ3P_s${s}_MISSING $(date -u +%H:%M)" >> $ST; break; }
      r=$((r+1)); sed -i "/^LQ3P_s${s}_FAIL$/d" logs/PROD_queue.status; echo "RETRY LQ3P_s$s $(date -u +%H:%M)" >> $ST; (CX_QTD=3 setsid nohup ./job_prod.sh LQ3P $s "$X" > /dev/null 2>&1 < /dev/null &)
    fi; sleep 20; done; done
for t in 1 2 3 4 5 6; do timeout 180 rsync -a -e "$SSH" $(ls runs/LQ3P_s96.pt runs/LQ3P_s197.pt runs/LQ3P_s300.pt runs/LQP_s96.pt runs/LQP_s197.pt 2>/dev/null) root@ssh6.vast.ai:/workspace/cx/runs/ < /dev/null && { echo "LQ3P_SHIPPED $(date -u +%H:%M)" >> $ST; break; }; sleep 20; done
echo "CHAIN_LQ3P_END $(date -u +%H:%M)" >> $ST
