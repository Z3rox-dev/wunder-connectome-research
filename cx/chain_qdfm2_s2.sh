#!/bin/bash
# 11-10 (s2): after the mirror production -> QDFM2 s96/197/300 = in-period members (train + V1 x3) with the mirror (all regimes) AND the mirrored-world mask weights (--maskwm pm2_mir); judge on main against QDF / QDFM.
cd /workspace/cx
until grep -q "PROD_M2_DONE\|_FAIL" logs/prod_m2.status 2>/dev/null; do sleep 20; done
while ps -eo args | grep -q "[t]rain.py --name"; do sleep 15; done; sleep 5
for s in 96 197 300; do (CX_QTD=1 setsid nohup ./job_inp.sh QDFM2 $s "--mirror exact --pmirror 0.5 --maskwm pm2_mir" > /dev/null 2>&1 < /dev/null &); sleep 45; done
