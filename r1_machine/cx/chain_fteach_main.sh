#!/bin/bash
# 11-11 (main, detached): better cross-fitted F-step teachers.  QE3WM12 s96/197/300 (train + V2 x3, CX_QTD=3 + mirror, 12 epochs; one relaunch per crash) are the V1-side counterpart of QE3M12 (train + V1 x3).
# Then  MQUF  = 0.5 * E8ARTK.orig + 0.5 * [V2 rows from QE3M12 x3 + QDFM12 x3, V1 rows from QE3WM12 x3]   (A side, r1-r3; r0 rows stay those of MQAF on s2)
#       MQUBF = 0.5 * LTARTK.orig + 0.5 * [same members]                                                  (B side)
# shipped to s2:/dev/shm/valid_tchMQUF.npy, valid_tchMQUBF.npy.  Markers: logs/fteach.status
cd /workspace/cx; ST=logs/fteach.status; SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -p35988"; X="--mirror exact --pmirror 0.5 --epochs 12"; echo "START $(date -u +%H:%M)" >> $ST; sleep 200
for s in 96 197 300; do r=0
  until grep -q "QE3WM12_s${s}_DONE" logs/INW_queue.status 2>/dev/null; do
    if grep -q "QE3WM12_s${s}_FAIL" logs/INW_queue.status 2>/dev/null; then
      [ $r -ge 2 ] && { echo "QE3WM12_s${s}_MISSING $(date -u +%H:%M)" >> $ST; break; }
      r=$((r+1)); sed -i "/^QE3WM12_s${s}_FAIL$/d" logs/INW_queue.status; echo "RETRY QE3WM12_s$s $(date -u +%H:%M)" >> $ST; (CX_QTD=3 setsid nohup ./job_inw.sh QE3WM12 $s "$X" > /dev/null 2>&1 < /dev/null &)
    fi; sleep 20; done; done
while ps -eo args | grep -q "[t]rain.py --name"; do sleep 15; done; sleep 5
MW=$(for s in 96 197 300; do [ -f runs/QE3WM12_s$s.pt ] && echo -n "QE3WM12_s$s,"; done | sed 's/,$//'); [ $(echo $MW | tr ',' ' ' | wc -w) -ge 2 ] || { echo "MEMBERS_FAIL $(date -u +%H:%M)" >> $ST; exit 1; }
XF="QE3M12_s96,QE3M12_s197,QE3M12_s300,QDFM12_s96,QDFM12_s197,QDFM12_s300:$MW"
for pair in MQUF:E8ARTK.orig MQUBF:LTARTK.orig; do
  f=${pair%%:*}; far=${pair##*:}
  CX_QTD=3 CX_FASTSCAN=1 /venv/main/bin/python mix_qtd.py $f $far $XF 0.5 xfit /dev/shm > logs/mix_$f.log 2>&1; grep -q MIXQ_DONE logs/mix_$f.log || { echo "${f}_FAIL $(date -u +%H:%M)" >> $ST; exit 1; }
  ok=0; for t in 1 2 3 4; do timeout 600 rsync -a -e "$SSH" /dev/shm/valid_tch$f.npy root@ssh6.vast.ai:/dev/shm/valid_tch$f.npy.tmp < /dev/null && timeout 60 $SSH root@ssh6.vast.ai "mv /dev/shm/valid_tch$f.npy.tmp /dev/shm/valid_tch$f.npy" < /dev/null && { echo "${f}_SHIPPED $(date -u +%H:%M)" >> $ST; rm -f /dev/shm/valid_tch$f.npy; ok=1; break; }; sleep 20; done
  [ $ok = 1 ] || { echo "${f}_SHIP_FAIL $(date -u +%H:%M)" >> $ST; exit 1; }
done
echo "FTEACH_DONE $(date -u +%H:%M)" >> $ST
