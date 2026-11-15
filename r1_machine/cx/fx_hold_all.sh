#!/bin/bash
cd /workspace/cx; PY=/venv/main/bin/python
for grp in "HON5q HON5s HON5w" "HON5t HON5v HONQz" "HON5R1 HON5R2 HON5R3" "HON1s HON5x HON5p"; do
  for n in $grp; do [ -d /workspace/out/$n ] && ( $PY fx_run_pkg_hold.py /workspace/out/$n $n 14 > logs/fx_hold_$n.log 2>&1 ) & done
  wait
done
echo HOLD_ALL_DONE >> logs/fx_hold_all.log
