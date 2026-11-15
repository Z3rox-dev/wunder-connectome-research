#!/bin/bash
# 11-11 (main, detached): QE3M12 = in-period members with BOTH member-level levers (CX_QTD=3 front-end + mirror on all regimes, 12 epochs).  One automatic relaunch per crashed job, then evaluation vs QDF -> logs/qe3m12_eval.log
cd /workspace/cx; E=/workspace/cx/handoff/nov10/eval_inp3.py; sleep 240
r=0; until [ "$(grep -c -E 'QE3M12_s[0-9]+_DONE' logs/INP_queue.status 2>/dev/null)" -ge 3 ]; do
  for s in 96 197 300; do if grep -q "QE3M12_s${s}_FAIL" logs/INP_queue.status 2>/dev/null && [ $r -lt 3 ]; then r=$((r+1)); sed -i "/^QE3M12_s${s}_FAIL$/d" logs/INP_queue.status; (CX_QTD=3 setsid nohup ./job_inp.sh QE3M12 $s "--mirror exact --pmirror 0.5 --epochs 12" > /dev/null 2>&1 < /dev/null &); sleep 60; fi; done
  [ "$(ps -eo args | grep -c '[t]rain.py --name QE3M12_s')" = 0 ] && break; sleep 20; done; sleep 5
NEW=$(for s in 96 197 300; do [ -f runs/QE3M12_s$s.pt ] && echo -n "QE3M12_s$s,"; done | sed 's/,$//')
{ echo "=== QE3M12 (in-period, CX_QTD=3 + mirror all regimes, 12 epochs) vs QDF   [QDFM12 alone: singles +.0022, ENS +.0019; QE3F alone: +.0009 / +.0010]"; CX_NOSAVEQ=1 CX_FASTSCAN=1 CX_QTD=3 /venv/main/bin/python $E QDF_s96,QDF_s197,QDF_s300 $NEW; } > logs/qe3m12_eval.log 2>&1; echo "QE3M12_EVAL_DONE $(date -u +%H:%M)" >> logs/night_main.status
