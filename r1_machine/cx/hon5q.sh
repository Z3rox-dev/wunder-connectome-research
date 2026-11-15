#!/bin/bash
# honest package in the layout of agy s RT102: r1 pair WL5 RG + GLA, r2 one WL5 RG, r3 .55 WL5 RG + .45 WL4 RG   (honest students, teacher TQU), run like the site on V2
cd /workspace/cx; PY=/venv/main/bin/python
./build_w5.sh HON5q "runs_h/STQU_s96.pt:0.65,0.65,0.65 runs_h/STQU_s197.pt:0.35,0.35,0.35" "runs_h/STW5T_s96.pt:0.0,0.55,1.0 runs_h/STW5GT_s96.pt:0.0,0.45,0.0" "runs_h/STW5T_s96.pt:0.55 runs_h/STW4T_s96.pt:0.45" > logs/hon5q_build.log 2>&1
[ -s /workspace/out/HON5q/weights.npz ] || { echo HON5Q_BUILD_FAIL >> logs/hon5q.log; exit 1; }
$PY run_pkg_v2.py /workspace/out/HON5q HON5q_k v2 14 > logs/hon5q_run.log 2>&1
$PY cells.py 1,2,3 HON1s_k HON5s_k HON5p_k HON5q_k > logs/hon5q.log 2>&1
$PY cells.py 0,1,2,3 HON1s_k HON5s_k HON5p_k HON5q_k 2>&1 | tail -n 2 >> logs/hon5q.log
echo HON5Q_DONE >> logs/hon5q.log
