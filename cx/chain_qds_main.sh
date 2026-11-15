#!/bin/bash
# 11-10 (main): after the QDFM members and their evaluation -> QDS s300-500 = QD recipe + volume-scale augmentation (--vscale 3). Markers in logs/QDS_queue.status
cd /workspace/cx
until [ "$(ps aux | grep -c '[t]rain.py --name QDFM_s')" = 0 ]; do sleep 15; done; sleep 60
until [ "$(ps aux | grep -c '[e]val_inp2.py')" = 0 ]; do sleep 10; done; sleep 5
CX_QTD=1 EXTRA="--vscale 3" ./job_qtd.sh QDS 300 400 500
