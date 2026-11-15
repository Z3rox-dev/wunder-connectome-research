#!/bin/bash
# 11-10 night (main), DETACHED so it survives restarts of the assistant session:
#   1. when the QDFM16 members are done -> in-period evaluation against QDF  -> logs/qdfm16_eval.log
#   2. when s2 reports PROD_N_DONE and no training runs on main -> build and check the RT87 packages (fetch_pack_n.sh) -> logs/pack_n.log
# Markers: logs/night_main.status
cd /workspace/cx; ST=logs/night_main.status; SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -p35988"; echo "START $(date -u +%H:%M)" >> $ST
E=/workspace/cx/handoff/nov10/eval_inp3.py
until [ "$(grep -c -E 'QDFM16_s[0-9]+_DONE' logs/INP_queue.status 2>/dev/null)" -ge 3 ] || [ "$(ps -eo args | grep -c '[t]rain.py --name QDFM16_s')" = 0 ]; do sleep 20; done; sleep 5
NEW=$(for s in 96 197 300; do [ -f runs/QDFM16_s$s.pt ] && echo -n "QDFM16_s$s,"; done | sed 's/,$//')
{ echo "=== QDFM16 (mirror all regimes, 16 epochs, in-period) vs QDF   [8 ep: singles +.0020, ensemble +.0014; 12 ep: +.0022 / +.0019]"; CX_NOSAVEQ=1 CX_FASTSCAN=1 CX_QTD=1 /venv/main/bin/python $E QDF_s96,QDF_s197,QDF_s300 $NEW; } > logs/qdfm16_eval.log 2>&1; echo "QDFM16_EVAL_DONE $(date -u +%H:%M)" >> $ST
n=0; while true; do st=$(timeout 30 $SSH root@ssh6.vast.ai 'tail -5 /workspace/cx/logs/prod_n.status' < /dev/null 2>/dev/null | tr '\n' ' '); case "$st" in *PROD_N_DONE*) break;; *members_*FAIL*|*MQN*FAIL*|*file_*FAIL*|*N_s*_FAIL*|*NF_s*_FAIL*) echo "PRODUCTION_FAILED $(date -u +%H:%M) $st" >> $ST; exit 1;; esac; n=$((n+1)); [ $n -gt 600 ] && { echo "TIMEOUT $(date -u +%H:%M)" >> $ST; exit 1; }; sleep 45; done
while ps -eo args | grep -q "[t]rain.py --name\|[e]val_inp3"; do sleep 30; done; sleep 5
{ date -u; timeout 60 $SSH root@ssh6.vast.ai 'cd /workspace/cx; cat logs/prod_n.status; ls -la --time-style=+%m-%d_%H:%M runs/M[AB][12]5N*_s*.pt' < /dev/null; ./fetch_pack_n.sh a ab b a2; ls -la /workspace/submission_RT87*.zip; date -u; } > logs/pack_n.log 2>&1
echo "PACK_DONE $(date -u +%H:%M)" >> $ST
