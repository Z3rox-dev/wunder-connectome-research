#!/bin/bash
# 11-12 (main, detached; sessione Claude): OUT-OF-PERIOD member-level control for the large tick.  Solo-train (train only -> all valid):
# QBS s300/s400 = B recipe inputs (CX_QTD=0 old front-end + --sx 256,2048 slow context), QDX s300 = exact decode + slow context; vs QD s300/400/500 (exact decode, no slow context) and WLOB2ST.
# Question: does the recipe that wins on the SITE for r3 also win locally when it is the control?  -> logs/qbs_eval.log, markers logs/night_main.status
cd /workspace/cx; echo "QBS_START $(date -u +%H:%M)" >> logs/night_main.status
(CX_QTD=0 EXTRA="--sx 256,2048" ./job_qtd.sh QBS 300 400 > /dev/null 2>&1 &); sleep 100
(CX_QTD=1 EXTRA="--sx 256,2048" ./job_qtd.sh QDX 300 > /dev/null 2>&1 &); sleep 60
until grep -q QBS_QUEUE_END logs/QBS_queue.status 2>/dev/null && grep -q QDX_QUEUE_END logs/QDX_queue.status 2>/dev/null; do sleep 30; done
for n in QBS_s300 QBS_s400 QDX_s300; do [ -f runs/$n.pt ] || { sleep 20; if [ $n = QDX_s300 ]; then CX_QTD=1 EXTRA="--sx 256,2048" ./job_qtd.sh QDX 300; else CX_QTD=0 EXTRA="--sx 256,2048" ./job_qtd.sh QBS ${n#QBS_s}; fi > /dev/null 2>&1; }; done
G=""; B=$(for s in 300 400; do [ -f runs/QBS_s$s.pt ] && echo -n "QBS_s$s,"; done | sed 's/,$//'); [ -n "$B" ] && G="$G QBS=$B"; [ -f runs/QDX_s300.pt ] && G="$G QDX=QDX_s300"
CX_FASTSCAN=1 /venv/main/bin/python handoff/nov10/cmp_q.py QD=QD_s300,QD_s400,QD_s500 $G > logs/qbs_eval.log 2>&1
echo "QBS_DONE $(date -u +%H:%M)" >> logs/night_main.status
