#!/bin/bash
# 11-11 (main, detached) FOURTH ROUND, members: LQ3M s96/197/300 (CX_QTD=3 + mirror all regimes, 12 epochs; production recipe train + all valid x3) with one automatic relaunch per crash,
# then LQ3 s96/197/300 (CX_QTD=3, NO mirror, 8 epochs: teacher members for the r0 rows), then ship all of them to s2.  Markers: logs/chain_lq3.status
cd /workspace/cx; ST=logs/chain_lq3.status; SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -p35988"; echo "START $(date -u +%H:%M)" >> $ST
waitjobs() {      # waitjobs NAME "extra flags" seeds...
  local N=$1 X=$2; shift 2
  for s in "$@"; do r=0
    until grep -q "${N}_s${s}_DONE" logs/PROD_queue.status 2>/dev/null; do
      if grep -q "${N}_s${s}_FAIL" logs/PROD_queue.status 2>/dev/null; then
        [ $r -ge 2 ] && { echo "${N}_s${s}_MISSING $(date -u +%H:%M)" >> $ST; break; }
        r=$((r+1)); sed -i "/^${N}_s${s}_FAIL$/d" logs/PROD_queue.status; echo "RETRY ${N}_s$s $(date -u +%H:%M)" >> $ST; (CX_QTD=3 setsid nohup ./job_prod.sh $N $s "$X" > /dev/null 2>&1 < /dev/null &)
      fi; sleep 20; done; done; }
waitjobs LQ3M "--mirror exact --pmirror 0.5 --epochs 12" 96 197 300; echo "LQ3M_DONE $(date -u +%H:%M)" >> $ST
while ps -eo args | grep -q "[t]rain.py --name"; do sleep 15; done; sleep 5
for s in 96 197 300; do (CX_QTD=3 setsid nohup ./job_prod.sh LQ3 $s "" > /dev/null 2>&1 < /dev/null &); sleep 45; done; sleep 60
waitjobs LQ3 "" 96 197 300; echo "LQ3_DONE $(date -u +%H:%M)" >> $ST
for t in 1 2 3 4 5 6; do timeout 180 rsync -a -e "$SSH" $(ls runs/LQ3M_s96.pt runs/LQ3M_s197.pt runs/LQ3M_s300.pt runs/LQ3_s96.pt runs/LQ3_s197.pt runs/LQ3_s300.pt 2>/dev/null) root@ssh6.vast.ai:/workspace/cx/runs/ < /dev/null && { echo "MEMBERS_SHIPPED $(date -u +%H:%M)" >> $ST; break; }; sleep 20; done
echo "CHAIN_LQ3_END $(date -u +%H:%M)" >> $ST
