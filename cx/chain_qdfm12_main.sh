#!/bin/bash
# 11-10 (main): after chain_main_m2.sh -> QDFM12 s96/197/300 = in-period mirror members (train + V1 x3, all regimes) with 12 epochs instead of 8 (does the doubled data pay for longer training?)
cd /workspace/cx
until grep -q "CHAIN_M2_DONE\|_FAIL" logs/chain_m2.status 2>/dev/null || [ "$(ps -eo args | grep -c '[.]/chain_main_m2')" = 0 ]; do sleep 20; done
while ps -eo args | grep -q "[t]rain.py --name\|[m]ix_qtd.py"; do sleep 15; done; sleep 5
for s in 96 197 300; do (CX_QTD=1 setsid nohup ./job_inp.sh QDFM12 $s "--mirror exact --pmirror 0.5 --epochs 12" > /dev/null 2>&1 < /dev/null &); sleep 45; done
