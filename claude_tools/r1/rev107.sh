#!/bin/bash
# honest twins (weights of HON5q) with the OPPOSITE of the RT107 rules on old large-tick rows, run like the site on V2
cd /workspace/cx; PY=/venv/main/bin/python
$PY mkrow2.py /workspace/out/HON5q /workspace/out/HON5R1 300 1000 1.6 100 300 0.8 x x x x
$PY mkrow2.py /workspace/out/HON5q /workspace/out/HON5R2 300 1000 1.6 x x x x x x x
$PY mkrow2.py /workspace/out/HON5q /workspace/out/HON5R3 x x x 100 300 0.8 x x x x
for n in HON5R1 HON5R2 HON5R3; do rm -rf /workspace/out/$n/__pycache__; ( $PY run_pkg_v2.py /workspace/out/$n ${n}_k v2 14 > logs/fx_${n}_run.log 2>&1 ) & done
wait
$PY cells.py 3 HON5q_k HON5w_k HON5R1_k HON5R2_k HON5R3_k > logs/fx_rev107.log 2>&1
$PY boot2.py HON5q_k HON5w_k HON5R1_k HON5R2_k HON5R3_k >> logs/fx_rev107.log 2>&1
echo REV107_DONE >> logs/fx_rev107.log
