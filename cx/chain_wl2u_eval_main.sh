#!/bin/bash
# waits for WL2U_DONE / WL2U_FAIL on s2 (or 4 h), copies the 3 checkpoints to main, then evaluates on the main GPU when it is free
cd /workspace/cx; S=/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad; SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=20 -p35988 root@ssh6.vast.ai"
t0=$(date +%s)
while true; do
  st=$($SSH 'tail -5 /workspace/cx/logs/night_s2.status' 2>/dev/null | grep -E "WL2U_(DONE|FAIL)" | tail -1)
  [ -n "$st" ] && break
  [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "WL2U_EVAL_TIMEOUT $(date -u +%FT%TZ)" >> logs/night_main.status; exit 1; }
  sleep 120
done
echo "$st" | grep -q FAIL && { echo "WL2U_EVAL_SKIPPED_TRAIN_FAIL $(date -u +%FT%TZ)" >> logs/night_main.status; exit 1; }
for s in 300 400 500; do scp -o BatchMode=yes -o StrictHostKeyChecking=yes -P 35988 root@ssh6.vast.ai:/dev/shm/cl_r/WL2U_s$s.pt agy_exp/runs/WL2U_s$s.pt >/dev/null 2>&1 || scp -o BatchMode=yes -o StrictHostKeyChecking=yes -P 35988 root@ssh6.vast.ai:/dev/shm/cl_r/WL2U_s$s.pt agy_exp/runs/WL2U_s$s.pt >/dev/null 2>&1; done
ls agy_exp/runs/WL2U_s300.pt agy_exp/runs/WL2U_s400.pt agy_exp/runs/WL2U_s500.pt >/dev/null 2>&1 || { echo "WL2U_EVAL_COPY_FAIL $(date -u +%FT%TZ)" >> logs/night_main.status; exit 1; }
# wait until the main GPU has no compute process for 2 minutes
idle=0; while [ $idle -lt 4 ]; do n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); if [ "$n" = "0" ]; then idle=$((idle+1)); else idle=0; fi; sleep 30; done
echo "WL2U_EVAL_START $(date -u +%FT%TZ)" >> logs/night_main.status
CX_EVAL_BS=16 /venv/main/bin/python $S/bas/eval_wl2u.py WL2U > logs/wl2u_eval.log 2>&1 && echo "WL2U_EVAL_DONE $(date -u +%FT%TZ)" >> logs/night_main.status || echo "WL2U_EVAL_FAIL $(date -u +%FT%TZ)" >> logs/night_main.status
