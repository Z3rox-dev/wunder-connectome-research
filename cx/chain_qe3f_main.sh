#!/bin/bash
# 11-11 (main, detached): when the QE3F members (in-period, exact volume front-end + levels of the old unmix in the 4th slot, CX_QTD=3) are done -> evaluation against QDF -> logs/qe3f_eval.log
cd /workspace/cx; E=/workspace/cx/handoff/nov10/eval_inp3.py; sleep 240
r=0; until [ "$(grep -c -E 'QE3F_s[0-9]+_DONE' logs/INP_queue.status 2>/dev/null)" -ge 3 ]; do
  for s in 96 197 300; do if grep -q "QE3F_s${s}_FAIL" logs/INP_queue.status 2>/dev/null && [ $r -lt 2 ]; then r=$((r+1)); sed -i "/^QE3F_s${s}_FAIL$/d" logs/INP_queue.status; (CX_QTD=3 setsid nohup ./job_inp.sh QE3F $s "" > /dev/null 2>&1 < /dev/null &); sleep 60; fi; done
  [ "$(ps -eo args | grep -c '[t]rain.py --name QE3F_s')" = 0 ] && break; sleep 20; done; sleep 5
NEW=$(for s in 96 197 300; do [ -f runs/QE3F_s$s.pt ] && echo -n "QE3F_s$s,"; done | sed 's/,$//')
{ echo "=== QE3F (in-period, CX_QTD=3: exact decode + old-unmix levels) vs QDF (CX_QTD=1)"; CX_NOSAVEQ=1 CX_FASTSCAN=1 CX_QTD=3 /venv/main/bin/python $E QDF_s96,QDF_s197,QDF_s300 $NEW; } > logs/qe3f_eval.log 2>&1; echo "QE3F_EVAL_DONE $(date -u +%H:%M)" >> logs/night_main.status
