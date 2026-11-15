#!/bin/bash
# 11-12 (sessione Claude): membri WL2U s400/s500 su main (s300 resta su s2), poi giudizio (bas/eval_wl2u.py) -> logs/wl2u_eval.log
cd /workspace/cx; S=/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16
run() {
  s=$1
  for try in 1 2 3; do
    grep -q "^DONE" logs/WL2U_s$s.log 2>/dev/null && break
    WLOB_STALE2=1 /venv/main/bin/python agy_exp/train_wlob2.py --name WL2U_s$s --addvalid '' --mirror exact --pmirror 0.5 --mirreg 1,2,3 --seed $s --evals 2 --epochs 12 > logs/WL2U_s$s.log 2>&1
    grep -q "^DONE" logs/WL2U_s$s.log && break
    echo "WL2U_s$s try $try failed $(date -u +%FT%TZ)" >> logs/night_main.status
  done
}
echo "WL2U_MAIN_START $(date -u +%FT%TZ)" >> logs/night_main.status
run 400 & sleep 40; run 500 &
wait
grep -q "^DONE" logs/WL2U_s400.log && grep -q "^DONE" logs/WL2U_s500.log || { echo "WL2U_MAIN_FAIL $(date -u +%FT%TZ)" >> logs/night_main.status; exit 1; }
echo "WL2U_MAIN_TRAINED $(date -u +%FT%TZ)" >> logs/night_main.status
t0=$(date +%s)
while true; do
  ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=20 -p35988 root@ssh6.vast.ai 'grep -q "^DONE" /workspace/cx/logs/WL2U_s300.log' 2>/dev/null && break
  [ $(( $(date +%s) - t0 )) -gt 7200 ] && { echo "WL2U_S300_TIMEOUT $(date -u +%FT%TZ)" >> logs/night_main.status; exit 1; }
  sleep 120
done
for try in 1 2 3; do scp -o BatchMode=yes -o StrictHostKeyChecking=yes -P 35988 root@ssh6.vast.ai:/dev/shm/cl_r/WL2U_s300.pt agy_exp/runs/WL2U_s300.pt >/dev/null 2>&1 && break; sleep 20; done
[ -s agy_exp/runs/WL2U_s300.pt ] || { echo "WL2U_EVAL_COPY_FAIL $(date -u +%FT%TZ)" >> logs/night_main.status; exit 1; }
echo "WL2U_EVAL_START $(date -u +%FT%TZ)" >> logs/night_main.status
/venv/main/bin/python $S/bas/eval_wl2u.py WL2U > logs/wl2u_eval.log 2>&1 && echo "WL2U_EVAL_DONE $(date -u +%FT%TZ)" >> logs/night_main.status || echo "WL2U_EVAL_FAIL $(date -u +%FT%TZ)" >> logs/night_main.status
