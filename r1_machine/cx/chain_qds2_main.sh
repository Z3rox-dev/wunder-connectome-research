#!/bin/bash
# 11-10 (main): after chain_main_m2.sh -> QDS s300-500 = QD recipe (solo-train) + volume-scale augmentation --vscale 3 (cross-period judge: train -> valid), then QDFS s96/197/300 = in-period (train + V1 x3) + --vscale 3 (must not lose against QDF).
cd /workspace/cx
until grep -q "CHAIN_M2_DONE\|_FAIL" logs/chain_m2.status 2>/dev/null || [ "$(ps -eo args | grep -c '[.]/chain_main_m2')" = 0 ]; do sleep 20; done
while ps -eo args | grep -q "[t]rain.py --name\|[m]ix_qtd.py"; do sleep 15; done; sleep 5
CX_QTD=1 EXTRA="--vscale 3" ./job_qtd.sh QDS 300 400 500
while ps -eo args | grep -q "[t]rain.py --name\|[c]mp_q.py"; do sleep 15; done; sleep 60
while ps -eo args | grep -q "[c]mp_q.py"; do sleep 15; done; sleep 5
for s in 96 197 300; do (CX_QTD=1 setsid nohup ./job_inp.sh QDFS $s "--vscale 3" > /dev/null 2>&1 < /dev/null &); sleep 45; done
