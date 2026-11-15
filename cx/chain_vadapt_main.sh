#!/bin/bash
# 11-11 (main, detached): run qt5/eval_vadapt.py (inference only, ~35 min) as soon as the GPU of main has had NO compute process for 2 minutes (agy's WLOB1 wave 1 running since 11:50 UTC). Markers in logs/night_main.status
cd /workspace/cx; n=0
until [ $n -ge 3 ]; do if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then n=$((n+1)); else n=0; fi; sleep 40; done
echo "VADAPT_START $(date -u +%H:%M)" >> logs/night_main.status
CX_FASTSCAN=1 CX_QTD=1 /venv/main/bin/python qt5/eval_vadapt.py QD_s300,QD_s400,QD_s500 100 all > logs/vadapt_solo.log 2>&1
echo "VADAPT_DONE $(date -u +%H:%M)" >> logs/night_main.status
