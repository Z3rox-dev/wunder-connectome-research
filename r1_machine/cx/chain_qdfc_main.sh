#!/bin/bash
# 11-11 (main, detached): QDFC12 = in-period mirror members (train + V1 x3, all regimes, 12 epochs, CX_QTD=1) + mirror-DOMAIN conditioning (--mcond 1: training-only flag for mirrored sequences, identity at inference).
# Question: does the flag remove the r0 damage of the mirror (i1 of r0 is not mirror symmetric) and turn it into a gain?  Controls: QDF (no mirror) and QDFM12 (same recipe without the flag).  One relaunch per crashed job; evaluation -> logs/qdfc12_eval.log
cd /workspace/cx; E=/workspace/cx/handoff/nov10/eval_inp3.py; F="--mirror exact --pmirror 0.5 --epochs 12 --mcond 1"
for s in 96 197 300; do (CX_QTD=1 setsid nohup ./job_inp.sh QDFC12 $s "$F" > /dev/null 2>&1 < /dev/null &); sleep 45; done; sleep 120
r=0; until [ "$(grep -c -E 'QDFC12_s[0-9]+_DONE' logs/INP_queue.status 2>/dev/null)" -ge 3 ]; do
  for s in 96 197 300; do if grep -q "QDFC12_s${s}_FAIL" logs/INP_queue.status 2>/dev/null && [ $r -lt 3 ]; then r=$((r+1)); sed -i "/^QDFC12_s${s}_FAIL$/d" logs/INP_queue.status; (CX_QTD=1 setsid nohup ./job_inp.sh QDFC12 $s "$F" > /dev/null 2>&1 < /dev/null &); sleep 60; fi; done
  [ "$(ps -eo args | grep -c '[t]rain.py --name QDFC12_s')" = 0 ] && break; sleep 20; done; sleep 5
NEW=$(for s in 96 197 300; do [ -f runs/QDFC12_s$s.pt ] && echo -n "QDFC12_s$s,"; done | sed 's/,$//')
{ echo "=== QDFC12 (mirror all regimes + mirror-domain flag, 12 epochs) vs QDF (no mirror)   [QDFM12 without the flag: singles +.0022, ENS +.0019, r0 negative]"; CX_NOSAVEQ=1 CX_FASTSCAN=1 CX_QTD=1 /venv/main/bin/python $E QDF_s96,QDF_s197,QDF_s300 $NEW
  echo; echo "=== QDFC12 vs QDFM12 (same recipe without the flag)"; CX_NOSAVEQ=1 CX_FASTSCAN=1 CX_QTD=1 /venv/main/bin/python $E QDFM12_s96,QDFM12_s197,QDFM12_s300 $NEW; } > logs/qdfc12_eval.log 2>&1; echo "QDFC12_EVAL_DONE $(date -u +%H:%M)" >> logs/night_main.status
