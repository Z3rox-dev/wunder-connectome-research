#!/bin/bash
# 11-11 (main, detached; sessione Claude): OUT-OF-PERIOD judge of agy's WLOB2R architecture after the site verdict RT93 = .66765 (-.0018 vs RT91ab).
# WLOB2ST s300/400/500 = exactly the WLOB2R recipe (agy_exp/run_wave2_main.sh) but trained on the TRAIN period only (--addvalid ''), then scored on ALL valid (a different period, like the test)
# against the solo-train QD group (s300/400/500, cached predictions).  One relaunch per crashed job.  -> logs/wlobst_eval.log, markers in logs/night_main.status
cd /workspace/cx; export CX_EVAL_BS=16 TORCH_NT=6
run() { /venv/main/bin/python3 -u agy_exp/train_wlob2.py --name WLOB2ST_s$1 --outdir /workspace/cx/agy_exp/runs --cell rglru-H192-k4 --layers 3 --hid 192 --s_hid 48 --inst_hid 128 \
  --um_var 3 --odrop 0.06 --ema 0.995 --epochs 12 --wd 0.02 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --evals 2 --addvalid '' --seed $1 > agy_exp/logs/WLOB2ST_s$1.log 2>&1; }
job() { run $1 || { sleep 30; run $1; } || echo "WLOB2ST_s$1_FAIL $(date -u +%H:%M)" >> logs/night_main.status; }
echo "WLOBST_START $(date -u +%H:%M)" >> logs/night_main.status
job 300 & sleep 45; job 400 & sleep 45; job 500 & wait
CX_FASTSCAN=1 /venv/main/bin/python -u qt5/eval_wlobst.py > logs/wlobst_eval.log 2>&1
echo "WLOBST_DONE $(date -u +%H:%M)" >> logs/night_main.status
