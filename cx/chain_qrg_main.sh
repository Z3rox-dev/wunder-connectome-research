#!/bin/bash
# 11-12 (main, detached; sessione Claude): RG-LRU cell (agy's fp32-native RGLRUNetV3, 3 layers) behind the STANDARD exact-decode front-end, solo-train members QRG s300/400/500 vs QD (minGRU 2 layers, same front-end, same recipe).
# Question: does the cell upgrade help r0 (43% of the small-tick energy) where the WorldLOB front-end fails?  -> logs/qrg_eval.log, markers logs/night_main.status
cd /workspace/cx; echo "QRG_START $(date -u +%H:%M)" >> logs/night_main.status; rm -f logs/QRG_queue.status
CX_QTD=1 EXTRA="--cell rglru-H192-k4-c1536 --layers 3" ./job_qtd.sh QRG 300 400 500 > /dev/null 2>&1
for s in 300 400 500; do [ -f runs/QRG_s$s.pt ] || { sleep 30; CX_QTD=1 EXTRA="--cell rglru-H192-k4-c1536 --layers 3" ./job_qtd.sh QRG $s > /dev/null 2>&1; }; done
N=$(for s in 300 400 500; do [ -f runs/QRG_s$s.pt ] && echo -n "QRG_s$s,"; done | sed 's/,$//')
CX_FASTSCAN=1 CX_QTD=1 /venv/main/bin/python handoff/nov10/cmp_q.py QD=QD_s300,QD_s400,QD_s500 QRG=$N > logs/qrg_eval.log 2>&1
echo "QRG_DONE $(date -u +%H:%M)" >> logs/night_main.status
