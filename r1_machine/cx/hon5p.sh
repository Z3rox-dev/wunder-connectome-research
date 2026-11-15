#!/bin/bash
# honest package with the WorldLOB5 PAIR (RG-LRUv5 + GLAv5 honest students, teacher TQU) on r1-r3, run like the site on V2
cd /workspace/cx; PY=/venv/main/bin/python
./build_w5.sh HON5p "runs_h/STQU_s96.pt:0.65,0.65,0.65 runs_h/STQU_s197.pt:0.35,0.35,0.35" "runs_h/STW5T_s96.pt:0.0,0.55,0.55 runs_h/STW5GT_s96.pt:0.0,0.45,0.45" "runs_h/STW5T_s96.pt:0.55 runs_h/STW5GT_s96.pt:0.45" > logs/hon5p_build.log 2>&1
[ -s /workspace/out/HON5p/weights.npz ] || { echo HON5P_BUILD_FAIL >> logs/hon5p.log; exit 1; }
./build_w5.sh HON5g "runs_h/STQU_s96.pt:0.65,0.65,0.65 runs_h/STQU_s197.pt:0.35,0.35,0.35" "runs_h/STW5GT_s96.pt:0.0,1.0,1.0" "runs_h/STW5GT_s96.pt:1.0" > logs/hon5g_build.log 2>&1
$PY run_pkg_v2.py /workspace/out/HON5p HON5p_k v2 14 > logs/hon5p_run.log 2>&1
$PY run_pkg_v2.py /workspace/out/HON5g HON5g_k v2 14 > logs/hon5g_run.log 2>&1
$PY cells.py 0,1,2,3 HON5s_k HON5p_k HON5g_k HON4s_k > logs/hon5p.log 2>&1
echo HON5P_DONE >> logs/hon5p.log
