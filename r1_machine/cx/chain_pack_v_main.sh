#!/bin/bash
# 11-11 (main, detached): when s2 reports FREDO_DONE (F-steps redone with the better F-teachers) and no training runs on main -> fetch MA15SV_s96, MA25SV_s197, MB15TV_s96, MB25TV_s197 and build RT91a / RT91b / RT91ab -> logs/pack_v.log
cd /workspace/cx; ST=logs/night_main.status; SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -p35988"
n=0; while true; do st=$(timeout 30 $SSH root@ssh6.vast.ai 'tail -3 /workspace/cx/logs/fredo.status' < /dev/null 2>/dev/null | tr '\n' ' '); case "$st" in *FREDO_DONE*) break;; *_FAIL*) echo "FREDO_FAILED $(date -u +%H:%M) $st" >> $ST; exit 1;; esac; n=$((n+1)); [ $n -gt 600 ] && { echo "PACK_V_TIMEOUT $(date -u +%H:%M)" >> $ST; exit 1; }; sleep 45; done
while ps -eo args | grep -q "[t]rain.py --name\|[m]ix_qtd\|[e]val_inp3"; do sleep 30; done; sleep 5
{ date -u; timeout 60 $SSH root@ssh6.vast.ai 'cd /workspace/cx; cat logs/fredo.status; ls -la --time-style=+%m-%d_%H:%M runs/M[AB][12]5[ST]V_s*.pt; for n in MA15SV_s96 MA25SV_s197 MB15TV_s96 MB25TV_s197; do echo "$n $(grep -a EVAL logs/$n.log | sed -E "s/.*\"v1\": ([0-9.]{6}).*\"v2\": ([0-9.]{6}).*/\1\/\2/" | tr "\n" " ")"; done' < /dev/null
  for t in 1 2 3 4 5 6; do timeout 180 rsync -a -e "$SSH" --include='M[AB][12]5[ST]V_s*.pt' --exclude='*' root@ssh6.vast.ai:/workspace/cx/runs/ runs/ < /dev/null && break; sleep 20; done
  WA="0.65,0.5,0.4"; WB="0.35,0.5,0.6"
  ./pack_m.sh RT91a_teach3A_F2_int8 "runs/MA15SV_s96.pt:$WA runs/MA25SV_s197.pt:$WB"
  ./pack_m.sh RT91b_teach16B_F2_int8 "runs/MA15QF_s96.pt:$WA runs/MA25QF_s197.pt:$WB" "0:runs/MB15TV_s96.pt 1:runs/MB25TV_s197.pt"
  ./pack_m.sh RT91ab_teachAB_F2_int8 "runs/MA15SV_s96.pt:$WA runs/MA25SV_s197.pt:$WB" "0:runs/MB15TV_s96.pt 1:runs/MB25TV_s197.pt"
  ls -la /workspace/submission_RT91*.zip; date -u; } > logs/pack_v.log 2>&1
echo "PACK_V_DONE $(date -u +%H:%M)" >> $ST
