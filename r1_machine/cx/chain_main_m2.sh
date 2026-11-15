#!/bin/bash
# 11-10 main side of the "mirror" production: ship the LQM members to s2, train the cross-fit mirror members QDWM (train + V2 x3), build the cross-fitted F-step teachers
# MQMF (A: E8ARTK.orig) and MQMBF (B: LTARTK.orig) with V2 rows from QDF+QDFM and V1 rows from QDW+QDWM, ship them to s2:/dev/shm.  Markers in logs/chain_m2.status
cd /workspace/cx; ST=logs/chain_m2.status; SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -p35988"; MIRR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"; echo "START $(date -u +%H:%M)" >> $ST
waitst() { n=0; until grep -q "$1" $2 2>/dev/null; do grep -q "${1/_DONE/_FAIL}" $2 2>/dev/null && return 1; sleep 20; n=$((n+1)); [ $n -gt 360 ] && return 1; done; return 0; }
for s in 96 197 300; do waitst LQM_s${s}_DONE logs/PROD_queue.status || { echo "LQM_s${s}_MISSING $(date -u +%H:%M)" >> $ST; }; done
ls runs/LQM_s96.pt runs/LQM_s197.pt runs/LQM_s300.pt > /dev/null 2>&1 || echo "SOME_LQM_MISSING" >> $ST
for t in 1 2 3; do timeout 120 rsync -a -e "$SSH" $(ls runs/LQM_s96.pt runs/LQM_s197.pt runs/LQM_s300.pt 2>/dev/null) root@ssh6.vast.ai:/workspace/cx/runs/ < /dev/null && { echo "MEMBERS_SHIPPED $(date -u +%H:%M)" >> $ST; break; }; sleep 20; done
while ps -eo args | grep -q "[t]rain.py --name"; do sleep 15; done; sleep 5
for s in 96 197 300; do (CX_QTD=1 setsid nohup ./job_inw.sh QDWM $s "$MIRR" > /dev/null 2>&1 < /dev/null &); sleep 45; done
for s in 96 197 300; do waitst QDWM_s${s}_DONE logs/INW_queue.status || { echo "QDWM_s${s}_FAIL $(date -u +%H:%M)" >> $ST; exit 1; }; done; echo "QDWM_DONE $(date -u +%H:%M)" >> $ST
while ps -eo args | grep -q "[t]rain.py --name"; do sleep 15; done; sleep 5
XF="QDF_s96,QDF_s197,QDF_s300,QDFM_s96,QDFM_s197,QDFM_s300:QDW_s96,QDW_s197,QDW_s300,QDWM_s96,QDWM_s197,QDWM_s300"
for pair in MQMF:E8ARTK.orig MQMBF:LTARTK.orig; do
  f=${pair%%:*}; far=${pair##*:}
  CX_QTD=1 CX_FASTSCAN=1 /venv/main/bin/python mix_qtd.py $f $far $XF 0.5 xfit /dev/shm > logs/mix_$f.log 2>&1; grep -q MIXQ_DONE logs/mix_$f.log || { echo "${f}_FAIL $(date -u +%H:%M)" >> $ST; exit 1; }
  ok=0; for t in 1 2 3; do timeout 600 rsync -a -e "$SSH" /dev/shm/valid_tch$f.npy root@ssh6.vast.ai:/dev/shm/valid_tch$f.npy.tmp < /dev/null && timeout 60 $SSH root@ssh6.vast.ai "mv /dev/shm/valid_tch$f.npy.tmp /dev/shm/valid_tch$f.npy" < /dev/null && { echo "${f}_SHIPPED $(date -u +%H:%M)" >> $ST; rm -f /dev/shm/valid_tch$f.npy; ok=1; break; }; sleep 20; done
  [ $ok = 1 ] || { echo "${f}_SHIP_FAIL $(date -u +%H:%M)" >> $ST; exit 1; }
done
echo "CHAIN_M2_DONE $(date -u +%H:%M)" >> $ST
