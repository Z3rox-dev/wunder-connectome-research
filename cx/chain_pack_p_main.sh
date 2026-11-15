#!/bin/bash
# 11-11 (main, detached): when s2 reports PROD_P_DONE and no training runs on main -> build and check the RT88 packages -> logs/pack_p.log; marker in logs/night_main.status
cd /workspace/cx; ST=logs/night_main.status; SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -p35988"
n=0; while true; do st=$(timeout 30 $SSH root@ssh6.vast.ai 'tail -4 /workspace/cx/logs/prod_p.status' < /dev/null 2>/dev/null | tr '\n' ' '); case "$st" in *PROD_P_DONE*) break;; *_FAIL*) echo "PROD_P_FAILED $(date -u +%H:%M) $st" >> $ST; exit 1;; esac; n=$((n+1)); [ $n -gt 600 ] && { echo "PACK_P_TIMEOUT $(date -u +%H:%M)" >> $ST; exit 1; }; sleep 45; done
while ps -eo args | grep -q "[t]rain.py --name\|[e]val_inp3"; do sleep 30; done; sleep 5
{ date -u; timeout 60 $SSH root@ssh6.vast.ai 'cd /workspace/cx; cat logs/prod_p.status; ls -la --time-style=+%m-%d_%H:%M runs/M[AB][12]5P*_s*.pt; for n in MA15P_s96 MA25P_s197 MB15P_s96 MB25P_s197 MA15PF_s96 MA25PF_s197 MB15PF_s96 MB25PF_s197; do echo "$n $(grep -a EVAL logs/$n.log | sed -E "s/.*\"v1\": ([0-9.]{6}).*\"v2\": ([0-9.]{6}).*/\1\/\2/" | tr "\n" " ")"; done' < /dev/null; ./fetch_pack_p.sh a ab b; ls -la /workspace/submission_RT88*.zip; date -u; } > logs/pack_p.log 2>&1
echo "PACK_P_DONE $(date -u +%H:%M)" >> $ST
